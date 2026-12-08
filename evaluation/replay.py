"""Offline replay of the real like / dislike events (Design §6.2), and what the logs show.

    python -m evaluation.replay      # results/replay.json

Events of interaction_events are replayed in time order through the RECO-04 updates. Before each
event, the dish it concerns is scored with the state built from the earlier events only (the user's
survey vector as the start, Wilson from everyone's earlier votes); the later half of the events is
the test part. The question per variant: does the score separate the dishes the user then liked from
those they disliked (ROC AUC, 95% bootstrap interval)? Exploration is left out: past impressions are
not stored per event.

The config_versions 4-7 are replayed with their own formulas and learning rules (additive mix,
Wilson with virtual votes at p₀ of the earlier votes, user vector from the mean dish clipped to
[0, 1], cosine around the mean dish); μ is the mean of the ready dish vectors.
"""

import asyncio
import sys
from dataclasses import replace

import asyncpg
import numpy as np

from app.services import scoring
from evaluation.common import (
    RESULTS_DIR,
    database_url,
    load_dishes,
    load_events,
    load_users,
    write_json,
)
from evaluation.simulate import CONFIG_1, VERSIONS, Policy, wilson

OUT_PATH = RESULTS_DIR / "replay.json"
TEST_SHARE = 0.5


def variants() -> list[Policy]:
    return [
        replace(CONFIG_1, name="config 1 (Final)"),
        Policy("Wilson only", k_prime=1e12),
        Policy("Explicit only (cosine with user vector)", kind="explicit"),
        *[replace(CONFIG_1, name=f"β_u = {v}", beta_u=v) for v in (0.01, 0.05, 0.1)],
        *[replace(CONFIG_1, name=f"k' = {v}", k_prime=v) for v in (3, 10)],
        *[replace(CONFIG_1, name=f"k = {v}", k=v) for v in (1, 10)],
        replace(CONFIG_1, name="Shift (cos + 1) / 2", norm="shift"),
        *VERSIONS,
    ]


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC; ties count one half."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def bootstrap(scores: np.ndarray, labels: np.ndarray, rounds: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    values = []
    for _ in range(rounds):
        idx = rng.integers(0, len(scores), len(scores))
        value = auc(scores[idx], labels[idx])
        if not np.isnan(value):
            values.append(value)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def replay(policy: Policy, dishes: dict[int, np.ndarray], events, users) -> np.ndarray:
    ids = np.array(sorted(dishes))
    index = {d: i for i, d in enumerate(ids)}
    matrix = np.array([dishes[d] for d in ids])
    center = matrix.mean(0)
    centered = policy.norm == "centered"
    space = matrix - center if centered else matrix
    norms = np.linalg.norm(space, axis=1)
    vec: dict[int, np.ndarray | None] = {}
    m: dict[int, float] = {}
    for row in users:
        vec[row.user_id] = None if row.initial_vec is None else np.array(row.initial_vec)
        m[row.user_id] = float(row.survey_answer_count)
    raw: dict[tuple[int, int], float] = {}
    inter: dict[tuple[int, int], int] = {}
    vote: dict[tuple[int, int], int] = {}
    likes = np.zeros(len(ids))
    dislikes = np.zeros(len(ids))

    scores = []
    for event in events:
        u, d = event.user_id, index[event.dish_id]
        v = vec.get(u)
        mu = m.get(u, 0.0)
        user = None if v is None else (v - center if centered else v)
        if user is not None and np.linalg.norm(user) > 0:
            known = norms > 0
            scale = np.where(known, norms, 1) * np.linalg.norm(user)
            cos = np.where(known, space @ user / scale, 0.0)
            if policy.norm == "shift":
                explicit_all = (cos + 1) / 2
            else:
                lo, hi = cos[known].min(), cos[known].max()
                spread = (cos - lo) / (hi - lo) if hi > lo else np.full_like(cos, 0.5)
                explicit_all = np.where(known, spread, 0.0)
            explicit = explicit_all[d]
            cosine = cos[d]
        else:
            explicit, cosine = 0.0, 0.0
        if policy.kind == "explicit":
            scores.append(cosine)
        else:
            n = inter.get((u, d), 0)
            alpha = n / (n + policy.k)
            r = raw.get((u, d), 0.0)
            implicit = 0.5 + 0.5 * r / (1 + abs(r))
            personalized = scoring.personalized_score(explicit, implicit, alpha, policy.mix)
            if policy.community == scoring.COMMUNITY_WILSON_PRIOR:
                p0 = scoring.overall_like_rate(int(likes.sum()), int(dislikes.sum()))
                w_score = scoring.wilson_with_prior(
                    int(likes[d]), int(dislikes[d]), policy.z, policy.prior_strength, p0
                )
            else:
                w_score = wilson(likes[d : d + 1], dislikes[d : d + 1], policy.z)[0]
            delta = mu / (mu + policy.k_prime)
            scores.append(delta * personalized + (1 - delta) * w_score)

        # RECO-04 (app/services/feedback.py)
        w = event.w
        raw[(u, d)] = raw.get((u, d), 0.0) + policy.beta_s * w
        inter[(u, d)] = inter.get((u, d), 0) + 1
        if v is not None:
            old = v
        elif policy.start == scoring.START_DISH_MEAN:
            old = center
        else:
            old = np.zeros(12)
        new = old + policy.beta_u * w * (matrix[d] - old)
        if policy.clip:
            new = np.clip(new, 0, 1)
        vec[u] = new if new.any() else None
        m[u] = mu + 1
        prev = vote.get((u, d), 0)
        if prev != w:
            likes[d] += int(w == 1) - int(prev == 1)
            dislikes[d] += int(w == -1) - int(prev == -1)
            vote[(u, d)] = w
    return np.array(scores)


async def log_stats() -> dict:
    """Feedback on dishes the service returned: rank of liked vs disliked items (config 1)."""
    conn = await asyncpg.connect(database_url())
    try:
        rows = await conn.fetch(
            "SELECT e.w, i.rank, i.is_returned, l.context"
            " FROM recommendation.interaction_events e"
            " JOIN recommendation.recommendation_items i"
            "   ON i.request_id = e.request_id AND i.dish_id = e.dish_id"
            " JOIN recommendation.recommendation_logs l ON l.request_id = e.request_id"
        )
        total_logs = await conn.fetchval("SELECT count(*) FROM recommendation.recommendation_logs")
        with_request = await conn.fetchval(
            "SELECT count(*) FROM recommendation.interaction_events WHERE request_id IS NOT NULL"
        )
    finally:
        await conn.close()
    buckets = {"1-3": (1, 3), "4-10": (4, 10), "11+": (11, 10**9)}
    out = {
        "recommendation_logs": total_logs,
        "events_with_request_id": with_request,
        "events_matched_to_logged_item": len(rows),
        "by_rank": {},
    }
    for name, (lo, hi) in buckets.items():
        ws = [r["w"] for r in rows if lo <= r["rank"] <= hi]
        out["by_rank"][name] = {
            "events": len(ws),
            "like_share": float(np.mean([w == 1 for w in ws])) if ws else None,
        }
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    dishes = {d.dish_id: np.array(d.vector) for d in asyncio.run(load_dishes())}
    events = asyncio.run(load_events())
    users = asyncio.run(load_users())
    labels = np.array([1 if e.w == 1 else 0 for e in events])
    cut = int(len(events) * (1 - TEST_SHARE))
    test = slice(cut, None)
    results = {}
    for policy in variants():
        scores = replay(policy, dishes, events, users)
        value = auc(scores[test], labels[test])
        lo, hi = bootstrap(scores[test], labels[test])
        results[policy.name] = {"auc": value, "ci95": [lo, hi]}
        print(f"{policy.name:40s} AUC {value:.3f} [{lo:.3f}, {hi:.3f}]")
    out = {
        "events": len(events),
        "likes": int(labels.sum()),
        "dislikes": int(len(labels) - labels.sum()),
        "users": len({e.user_id for e in events}),
        "users_with_survey": sum(1 for u in users if u.initial_vec is not None),
        "first_event": events[0].occurred_at,
        "last_event": events[-1].occurred_at,
        "test_events": len(labels[test]),
        "test_likes": int(labels[test].sum()),
        "test_dislikes": int(len(labels[test]) - labels[test].sum()),
        "variants": results,
        "logs": asyncio.run(log_stats()),
    }
    write_json(OUT_PATH, out)
    print(out["logs"])
    print(f"-> {OUT_PATH}")


if __name__ == "__main__":
    main()
