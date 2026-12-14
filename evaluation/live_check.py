"""Checks the state reco actually learned against the virtual users' known taste.

    python -m evaluation.live_check --core-database-url postgresql://angi_backend:backend_dev@localhost:5432/angi

Needs the virtual users of scripts/seed_virtual_users.py, with their feedback already received by
reco (outbox delivered). Two questions:

1. Learning: is each user vector that reco built from the likes / dislikes close to the user's true
   taste (cosine), and does it get closer with more feedback?
2. Ranking: with the live state (user vectors, implicit scores, dish_stats, impressions), does the
   production ranking (app.services.scoring.rank_candidates) put the dishes the user would like on
   top? For each user, 5 candidate sets of 80 orderable dishes in the backend's order (restaurant
   rating, then like_count) are ranked by each variant. NDCG@10 uses the true expected like
   probability sigmoid(1.5 · (z(cos(taste, dish)) + 0.5·quality)) as gain. Intervals are 95%
   bootstrap over users, paired with the active configuration. The config_versions 4-7 are ranked
   with their own params read from algorithm_configs, p₀ from dish_stats and μ (the mean ready
   vector of active dishes), as RECO-05 does.
3. Tags (not based on vectors): a user without a survey likes 5 dishes carrying one tag of
   core.dish_tags; with each version's learning rules and ranking, what share of the top 20 (the
   liked dishes left out) carries that tag? 20 draws per tag, over every orderable dish.
4. Conversation (Agent): the backend turns a stated taste ("cay nhiều", "không béo") into the
   request vector with AgentTasteOntology.Apply (angi-backend, AgentSessionPreferences.cs, ported
   below as backend_apply); reco ranks it with the conversation floor. Share of the top 20 of every
   orderable dish that has the stated taste, for a user without a profile and for virtual users.
5. Liked dishes in the top: share of each virtual user's top 10, over every orderable dish, that the
   user already liked (net positive implicit score), per version.
6. Real users: like-rate of the feedback attributed to a recommendation (interaction_events with a
   request_id), per config_version of that recommendation, virtual users left out.
"""

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass

import asyncpg
import numpy as np

from app.core.ontology import DIMENSIONS as DIMS
from app.services import scoring
from evaluation.common import DATA_DIR, RESULTS_DIR, database_url, write_json

TRUTH_PATH = DATA_DIR / "virtual_users_truth.json"
OUT_PATH = RESULTS_DIR / "live_check.json"
SETS_PER_USER = 5
N_CANDIDATES = 80
TOP_K = 10


@dataclass(frozen=True)
class Variant:
    name: str
    kind: str = "algo"  # algo | guest | random | rating | oracle
    k: float = 5
    k_prime: float = 5
    z: float = 1.96
    gamma: float = 0.0
    # algorithm_configs.params of a config_version: ranked exactly as RECO-05 ranks with it.
    config_version: int | None = None


VERSIONS = (4, 5, 6, 7)
TAGS = (10, 28, 16, 33, 5, 51, 50, 31, 30)  # dish groups, dietary and cooking tags of core.tags
TAG_DRAWS = 20
TAG_LIKES = 5
TAG_TOP = 20
CONVERSATION_TOP = 20
CONVERSATION_USERS = 100
LIKED_USERS = 100
REAL_MIN_FEEDBACK = 100  # attributed likes / dislikes per version before a like-rate means anything
# Stated tastes: (dimension, level) as the Agent extracts them; a dish "has" a level ≥ 0.5 when that
# level is 0.75 or more (nhiều), and at most 0.25 when it is 0 (không).
CONVERSATION_CASES = {
    "cay nhiều (spicy)": [("spicy", 1.0)],
    "ngọt nhiều (sweet)": [("sweet", 1.0)],
    "đậm đà (rich)": [("rich", 1.0)],
    "không béo (not fatty)": [("fatty", 0.0)],
    "chua + tươi (sour, fresh)": [("sour", 0.75), ("fresh", 0.75)],
    "cay, không ngọt (spicy, not sweet)": [("spicy", 0.75), ("sweet", 0.0)],
}


def variants(active: int) -> list[Variant]:
    return [
        Variant("Random order", kind="random"),
        Variant("Backend order (restaurant rating)", kind="rating"),
        Variant("Wilson only (guest ranking)", kind="guest"),
        Variant("config 1 / 3 (γ = 0)"),
        Variant("k' = 3", k_prime=3),
        Variant("k' = 10", k_prime=10),
        *[Variant(version_name(v, active), config_version=v) for v in VERSIONS],
        Variant("Oracle (true taste)", kind="oracle"),
    ]


def version_name(version: int, active: int) -> str:
    return f"config {version}" + (" (active)" if version == active else "")


def _vec(text: str | None) -> np.ndarray | None:
    return None if text is None else np.array([float(x) for x in text.strip("[]").split(",")])


async def load(core_url: str, truth: dict) -> dict:
    user_ids = [u["user_id"] for u in truth["users"]]
    reco = await asyncpg.connect(database_url())
    core = await asyncpg.connect(core_url)
    try:
        dishes = {
            r["dish_id"]: _vec(r["vec"])
            for r in await reco.fetch(
                "SELECT dish_id, vec::text AS vec FROM recommendation.dish_vectors"
                " WHERE status = 'ready' AND is_active"
            )
        }
        stats = {
            r["dish_id"]: (r["like_count"], r["dislike_count"])
            for r in await reco.fetch(
                "SELECT dish_id, like_count, dislike_count FROM recommendation.dish_stats"
            )
        }
        users = {
            r["user_id"]: r
            for r in await reco.fetch(
                "SELECT user_id, vec::text AS vec, total_interactions, total_shown,"
                " feedback_count FROM recommendation.user_preference_vectors"
                " WHERE user_id = ANY($1)",
                user_ids,
            )
        }
        scores: dict[int, dict[int, tuple[float, int, int]]] = {}
        for r in await reco.fetch(
            "SELECT user_id, dish_id, implicit_score, interaction_count, shown_count"
            " FROM recommendation.user_dish_scores WHERE user_id = ANY($1)",
            user_ids,
        ):
            scores.setdefault(r["user_id"], {})[r["dish_id"]] = (
                float(r["implicit_score"]),
                r["interaction_count"],
                r["shown_count"],
            )
        pipeline = {
            "core_feedbacks": await core.fetchval("SELECT count(*) FROM core.dish_feedbacks"),
            "outbox": {
                r["status"]: r["n"]
                for r in await core.fetch(
                    "SELECT status, count(*) AS n FROM core.outbox_messages"
                    " WHERE event_type = 'FEEDBACK_CREATED' GROUP BY status"
                )
            },
            "reco_events": await reco.fetchval(
                "SELECT count(*) FROM recommendation.interaction_events"
            ),
            "reco_events_by_config": {
                str(r["config_version"]): r["n"]
                for r in await reco.fetch(
                    "SELECT config_version, count(*) AS n FROM recommendation.interaction_events"
                    " GROUP BY config_version"
                )
            },
            "virtual_feedbacks": await core.fetchval(
                "SELECT count(*) FROM core.dish_feedbacks f JOIN core.users u ON u.id = f.user_id"
                " WHERE u.email LIKE 'virtual.user%@angi.test'"
            ),
            "virtual_reviews": await core.fetchval(
                "SELECT count(*) FROM core.restaurant_reviews v JOIN core.users u"
                " ON u.id = v.user_id WHERE u.email LIKE 'virtual.user%@angi.test'"
            ),
            "total_shown_virtual": await reco.fetchval(
                "SELECT COALESCE(sum(total_shown), 0) FROM recommendation.user_preference_vectors"
                " WHERE user_id = ANY($1)",
                user_ids,
            ),
            "active_config": await reco.fetchval(
                "SELECT config_version FROM recommendation.algorithm_configs WHERE is_active"
            ),
        }
        configs = {
            r["config_version"]: json.loads(r["params"])
            if isinstance(r["params"], str)
            else dict(r["params"])
            for r in await reco.fetch(
                "SELECT config_version, params FROM recommendation.algorithm_configs"
            )
        }
        tags: dict[int, set[int]] = {}
        for r in await core.fetch("SELECT dish_id, tag_id FROM core.dish_tags"):
            tags.setdefault(r["tag_id"], set()).add(r["dish_id"])
        tag_names = {r["id"]: r["name"] for r in await core.fetch("SELECT id, name FROM core.tags")}
        real_feedback = {
            str(r["config_version"]): {
                "likes": r["likes"],
                "dislikes": r["dislikes"],
                "feedback_users": r["users"],
            }
            for r in await reco.fetch(
                "SELECT l.config_version, count(*) FILTER (WHERE e.w = 1) AS likes,"
                " count(*) FILTER (WHERE e.w = -1) AS dislikes, count(DISTINCT e.user_id) AS users"
                " FROM recommendation.interaction_events e"
                " JOIN recommendation.recommendation_logs l ON l.request_id = e.request_id"
                " WHERE NOT (e.user_id = ANY($1)) GROUP BY l.config_version",
                user_ids,
            )
        }
        real_logs = {
            str(r["config_version"]): {"requests": r["n"], "users": r["users"]}
            for r in await reco.fetch(
                "SELECT config_version, count(*) AS n, count(DISTINCT user_id) AS users"
                " FROM recommendation.recommendation_logs WHERE NOT (user_id = ANY($1))"
                " GROUP BY config_version",
                user_ids,
            )
        }
        order = await core.fetch(
            """
            SELECT d.id FROM core.dishes d JOIN core.restaurants r ON r.id = d.restaurant_id
            WHERE d.status = 'active' AND d.is_available AND r.deleted_at IS NULL
              AND r.verification_status = 'verified' AND r.operating_status = 'open'
              AND r.moderation_status = 'visible'
            ORDER BY r.rating_avg DESC, d.like_count DESC, d.id
            """
        )
    finally:
        await reco.close()
        await core.close()
    ranked = [r["id"] for r in order if r["id"] in dishes]
    return {
        "dishes": dishes,
        "stats": stats,
        "users": users,
        "scores": scores,
        "backend_order": ranked,
        "pipeline": pipeline,
        "configs": configs,
        "tags": tags,
        "tag_names": tag_names,
        "real": {"feedback": real_feedback, "logs": real_logs},
    }


def variant_params(v: Variant, configs: dict[int, dict]) -> scoring.Params:
    if v.config_version is not None:
        return scoring.Params.from_config(configs[v.config_version])
    return scoring.Params(k=v.k, k_prime=v.k_prime, z=v.z, gamma=v.gamma)


def tag_check(
    data: dict, order: list[int], p0: float, mu: list[float] | None, active: int, rng
) -> dict:
    """Section 3 of the module docstring: share of the tag in the top 20, per version."""
    dishes, stats, tags = data["dishes"], data["stats"], data["tags"]
    candidates_base = [
        scoring.Candidate(d, dishes[d].tolist(), *stats.get(d, (0, 0))) for d in order
    ]
    orderable = set(order)
    out: dict = {"draws": TAG_DRAWS, "likes": TAG_LIKES, "top": TAG_TOP, "tags": {}}
    shares: dict[int, list[float]] = {v: [] for v in VERSIONS}
    for tag in TAGS:
        pool = sorted(tags.get(tag, set()) & orderable)
        if len(pool) < TAG_LIKES:
            continue
        per_version: dict[int, list[float]] = {v: [] for v in VERSIONS}
        for _ in range(TAG_DRAWS):
            liked = {int(d) for d in rng.choice(pool, TAG_LIKES, replace=False)}
            for version in VERSIONS:
                config = data["configs"][version]
                learning = scoring.LearningParams.from_config(config)
                start = mu if learning.user_vector_start == scoring.START_DISH_MEAN else None
                vector = None
                for d in liked:
                    vector = scoring.move_user_vector(
                        vector,
                        dishes[d].tolist(),
                        learning.beta_u,
                        1,
                        start=start,
                        clip=learning.clip_user_vector,
                    )
                implicit = scoring.implicit_score(learning.beta_s)
                candidates = [
                    scoring.Candidate(
                        c.dish_id,
                        c.vector,
                        c.like_count,
                        c.dislike_count,
                        implicit=implicit if c.dish_id in liked else 0.5,
                        interaction_count=int(c.dish_id in liked),
                    )
                    for c in candidates_base
                ]
                ranked = scoring.rank_candidates(
                    candidates,
                    scoring.UserState(vector, TAG_LIKES, 0),
                    scoring.Params.from_config(config),
                    p0,
                    mu,
                )
                top = [c.dish_id for c in ranked if c.dish_id not in liked][:TAG_TOP]
                per_version[version].append(float(np.mean([d in tags[tag] for d in top])))
        out["tags"][data["tag_names"].get(tag, str(tag))] = {
            "base_rate": len(pool) / len(order),
            **{f"config {v}": float(np.mean(per_version[v])) for v in VERSIONS},
        }
        for v in VERSIONS:
            shares[v].extend(per_version[v])
    previous = max(v for v in VERSIONS if v < active) if active > min(VERSIONS) else active
    out["mean"] = {f"config {v}": float(np.mean(shares[v])) for v in VERSIONS}
    out["paired"] = {
        "versions": [active, previous],
        "difference": boot_ci(np.array(shares[active]) - np.array(shares[previous]), rng),
    }
    return out


def backend_apply(
    baseline: np.ndarray | None, targets: list[tuple[str, float]], centre: np.ndarray
) -> np.ndarray | None:
    """AgentTasteOntology.Apply of angi-backend (AgentSessionPreferences.cs, commit 997f06f): the
    request vector for the stated targets. Keep in step with the backend."""
    strong, middle_share, unstated = 0.75, 0.3, 0.1
    base = centre if baseline is None else baseline
    vector = base.copy()
    stated = set()
    for dimension, target in targets:
        i = DIMS.index(dimension)
        stated.add(i)
        if target >= strong:
            vector[i] = max(target, base[i])
        elif target <= 0:
            vector[i] = -1.0
        else:
            vector[i] = centre[i] + middle_share * (target - centre[i])
    if stated:
        for i in range(len(vector)):
            if i not in stated:
                vector[i] = centre[i] + unstated * (base[i] - centre[i])
    if not vector.any() or (baseline is None and not stated):
        return None
    return vector


def _fits(vec: np.ndarray, targets: list[tuple[str, float]]) -> bool:
    return all(
        vec[DIMS.index(d)] >= 0.5 if t >= 0.75 else vec[DIMS.index(d)] <= 0.25 for d, t in targets
    )


def conversation_check(data: dict, order: list[int], p0: float, mu: list[float], rng) -> dict:
    """Section 4 of the module docstring."""
    dishes, stats = data["dishes"], data["stats"]
    with_vec = [u for u, row in data["users"].items() if row["vec"] is not None]
    sample = sorted(rng.choice(with_vec, min(CONVERSATION_USERS, len(with_vec)), replace=False))
    matrix = np.array([dishes[d] for d in order])
    index = {d: i for i, d in enumerate(order)}
    out: dict = {"top": CONVERSATION_TOP, "users": len(sample), "cases": {}}
    for case, targets in CONVERSATION_CASES.items():
        fits = np.array([_fits(v, targets) for v in matrix])
        entry: dict = {"base_rate": float(fits.mean())}
        for version in (6, 7):
            params = scoring.Params.from_config(data["configs"][version])
            centre = np.array(mu) if params.centered else np.zeros(len(mu))
            shares = []
            for user in [None, *sample]:
                row = None if user is None else data["users"][user]
                baseline = None if row is None else _vec(row["vec"])
                vector = backend_apply(baseline, targets, centre)
                user_scores = {} if user is None else data["scores"].get(user, {})
                candidates = []
                for d in order:
                    implicit, n, shown = user_scores.get(d, (0.5, 0, 0))
                    candidates.append(
                        scoring.Candidate(
                            d, dishes[d].tolist(), *stats.get(d, (0, 0)), implicit, n, shown
                        )
                    )
                m = 0 if row is None else int(row["total_interactions"] or 0)
                state = scoring.UserState(
                    None if vector is None else vector.tolist(),
                    scoring.effective_m(m, vector is not None, params.conversation_m_min),
                    0 if row is None else int(row["total_shown"] or 0),
                )
                ranked = scoring.rank_candidates(candidates, state, params, p0, mu)
                top = [index[c.dish_id] for c in ranked[:CONVERSATION_TOP]]
                shares.append(float(fits[top].mean()))
            entry[f"config {version}"] = {
                "new_user": shares[0],
                "users": float(np.mean(shares[1:])),
            }
        out["cases"][case] = entry
        print(f"conversation {case}: {entry}")
    return out


def liked_share(data: dict, order: list[int], p0: float, mu: list[float], rng) -> dict:
    """Section 5 of the module docstring."""
    dishes, stats = data["dishes"], data["stats"]
    liked_by = {
        u: {d for d, (implicit, n, _) in scores.items() if n and implicit > 0.5}
        for u, scores in data["scores"].items()
        if u in data["users"]
    }
    users = sorted(u for u, liked in liked_by.items() if liked & set(order))
    sample = sorted(rng.choice(users, min(LIKED_USERS, len(users)), replace=False))
    out: dict = {"top": TOP_K, "users": len(sample)}
    shares: dict[int, list[float]] = {v: [] for v in VERSIONS}
    base = []
    for u in sample:
        row, user_scores = data["users"][u], data["scores"].get(u, {})
        vec = _vec(row["vec"])
        candidates = []
        for d in order:
            implicit, n, shown = user_scores.get(d, (0.5, 0, 0))
            candidates.append(
                scoring.Candidate(d, dishes[d].tolist(), *stats.get(d, (0, 0)), implicit, n, shown)
            )
        state = scoring.UserState(
            None if vec is None else vec.tolist(),
            int(row["total_interactions"] or 0),
            int(row["total_shown"] or 0),
        )
        base.append(len(liked_by[u] & set(order)) / len(order))
        for version in VERSIONS:
            params = scoring.Params.from_config(data["configs"][version])
            ranked = scoring.rank_candidates(candidates, state, params, p0, mu)
            top = [c.dish_id for c in ranked[:TOP_K]]
            shares[version].append(float(np.mean([d in liked_by[u] for d in top])))
    out["base_rate"] = float(np.mean(base))
    out["liked_per_user"] = float(np.mean([len(liked_by[u] & set(order)) for u in sample]))
    out["share"] = {f"config {v}": boot_ci(np.array(shares[v]), rng) for v in VERSIONS}
    print("liked share:", out["share"])
    return out


def real_like_rate(data: dict) -> dict:
    """Section 6 of the module docstring."""
    out = {}
    for version, logs in sorted(data["real"]["logs"].items()):
        fb = data["real"]["feedback"].get(version, {"likes": 0, "dislikes": 0, "feedback_users": 0})
        votes = fb["likes"] + fb["dislikes"]
        out[version] = {
            **logs,
            **fb,
            "feedback": votes,
            "like_rate": fb["likes"] / votes if votes else None,
        }
    return {"min_feedback": REAL_MIN_FEEDBACK, "versions": out}


def ndcg(gains_top: np.ndarray, gains_all: np.ndarray) -> float:
    discounts = 1 / np.log2(np.arange(2, TOP_K + 2))
    ideal = np.sort(gains_all)[::-1][:TOP_K]
    return float(gains_top[:TOP_K] @ discounts / (ideal @ discounts))


def boot_ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(2000)]
    return [
        float(values.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-database-url", required=True)
    args = parser.parse_args()
    truth = json.loads(TRUTH_PATH.read_text("utf-8"))
    data = asyncio.run(load(args.core_database_url, truth))
    dishes, order = data["dishes"], data["backend_order"]
    position = {d: i for i, d in enumerate(order)}
    matrix = np.array([dishes[d] for d in order])
    unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    quality = np.array([truth["dish_quality"].get(str(d), 0.0) for d in order])
    rng = np.random.default_rng(11)

    # 1. Learning ------------------------------------------------------------------------------
    # Raw cosine between a learned vector and the taste is misleading: non-negative vectors all have
    # cosines near 0.9, and a dislike can make a user vector negative (Design §3.2). What matters
    # is whether the vector orders the dishes like the true taste does: Spearman between
    # cos(vector, dish) and cos(taste, dish) over all dishes. Reference: the mean taste of the
    # population, i.e. what a system without personalization knows.
    def order_corr(a: np.ndarray, b: np.ndarray) -> float:
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])

    tastes = np.array([u["taste"] for u in truth["users"]])
    mean_taste = tastes.mean(0)
    learning = []
    for u in truth["users"]:
        row = data["users"].get(u["user_id"])
        if row is None or row["vec"] is None:
            continue
        vec, taste = _vec(row["vec"]), np.array(u["taste"])
        true_order = unit @ (taste / np.linalg.norm(taste))
        learned = unit @ (vec / np.linalg.norm(vec))
        population = unit @ (mean_taste / np.linalg.norm(mean_taste))
        learning.append(
            {
                "feedback": row["feedback_count"],
                "rho": order_corr(learned, true_order),
                "baseline": order_corr(population, true_order),
                "cos": float(vec @ taste / (np.linalg.norm(vec) * np.linalg.norm(taste))),
            }
        )
    buckets = {"1–4": (1, 4), "5–8": (5, 8), "9–12": (9, 12), "13+": (13, 10**6)}
    by_bucket = {}
    for name, (lo, hi) in buckets.items():
        xs = [x for x in learning if lo <= x["feedback"] <= hi]
        if xs:
            by_bucket[name] = {
                "users": len(xs),
                "rho": float(np.mean([x["rho"] for x in xs])),
                "baseline": float(np.mean([x["baseline"] for x in xs])),
                "cos": float(np.mean([x["cos"] for x in xs])),
                "negative_vectors": sum(1 for x in xs if x["cos"] < 0),
            }
    rho_all = np.array([x["rho"] for x in learning])
    base_all = np.array([x["baseline"] for x in learning])

    # 2. Ranking -------------------------------------------------------------------------------
    active = int(data["pipeline"]["active_config"])
    every = variants(active)
    likes_all = sum(x[0] for x in data["stats"].values())
    dislikes_all = sum(x[1] for x in data["stats"].values())
    p0 = scoring.overall_like_rate(likes_all, dislikes_all)
    mu = scoring.mean_vector([dishes[d].tolist() for d in order])
    results: dict[str, list[float]] = {v.name: [] for v in every}
    appearances: dict[str, list[int]] = {v.name: [] for v in every}
    for u in truth["users"]:
        row = data["users"].get(u["user_id"])
        if row is None:
            continue
        taste = np.array(u["taste"])
        cos = unit @ (taste / np.linalg.norm(taste))
        expected = (cos - cos.mean()) / cos.std() + 0.5 * quality
        gain = 1 / (1 + np.exp(-1.5 * expected))
        user_scores = data["scores"].get(u["user_id"], {})
        vec = _vec(row["vec"])
        state = scoring.UserState(
            vector=None if vec is None else vec.tolist(),
            m=int(row["total_interactions"] or 0),
            n_total=int(row["total_shown"] or 0),
        )
        per_variant = {v.name: [] for v in every}
        for _ in range(SETS_PER_USER):
            picked = np.sort(rng.choice(len(order), N_CANDIDATES, replace=False))  # backend order
            cand_ids = [order[i] for i in picked]
            candidates = []
            for d in cand_ids:
                implicit, n, shown = user_scores.get(d, (0.5, 0, 0))
                likes, dislikes = data["stats"].get(d, (0, 0))
                candidates.append(
                    scoring.Candidate(
                        dish_id=d,
                        vector=dishes[d].tolist(),
                        like_count=likes,
                        dislike_count=dislikes,
                        implicit=implicit,
                        interaction_count=n,
                        shown_count=shown,
                    )
                )
            g_all = gain[picked]
            for v in every:
                if v.kind == "random":
                    top = list(rng.permutation(cand_ids)[:TOP_K])
                elif v.kind == "rating":
                    top = cand_ids[:TOP_K]
                elif v.kind == "oracle":
                    top = [cand_ids[i] for i in np.argsort(-g_all, kind="stable")[:TOP_K]]
                else:
                    params = variant_params(v, data["configs"])
                    ranked = scoring.rank_candidates(
                        candidates, None if v.kind == "guest" else state, params, p0, mu
                    )
                    top = [c.dish_id for c in ranked[:TOP_K]]
                g_top = np.array([gain[position[d]] for d in top])
                per_variant[v.name].append(ndcg(g_top, g_all))
                appearances[v.name].extend(top)
        for name, vals in per_variant.items():
            results[name].append(float(np.mean(vals)))

    reference = version_name(active, active)
    ref = np.array(results[reference])
    ranking = {}
    for name, vals in results.items():
        arr = np.array(vals)
        ranking[name] = {
            "ndcg@10": boot_ci(arr, rng),
            "paired_vs_active": boot_ci(arr - ref, rng),
            "coverage@10": len(set(appearances[name])) / len(order),
        }
        print(
            f"{name:36s} NDCG {arr.mean():.3f}  Δ {np.mean(arr - ref):+.3f}"
            f"  cov {ranking[name]['coverage@10']:.3f}"
        )

    out = {
        "virtual_users": len(truth["users"]),
        "pipeline": data["pipeline"],
        "negative_vectors": sum(1 for x in learning if x["cos"] < 0),
        "users_with_vector": len(learning),
        "learning": {
            "mean_rho": boot_ci(rho_all, rng),
            "mean_baseline": boot_ci(base_all, rng),
            "paired_gain": boot_ci(rho_all - base_all, rng),
            "by_feedback": by_bucket,
        },
        "ranking": ranking,
        "reference": reference,
        "active_config": active,
        "p0": p0,
        "likes": likes_all,
        "dislikes": dislikes_all,
        "vectors_out_of_range": sum(
            1
            for row in data["users"].values()
            if row["vec"] is not None
            and ((_vec(row["vec"]) < 0).any() or (_vec(row["vec"]) > 1).any())
        ),
        "tag_check": tag_check(data, order, p0, mu, active, rng),
        "conversation": conversation_check(data, order, p0, mu, rng),
        "liked_share": liked_share(data, order, p0, mu, rng),
        "real_users": real_like_rate(data),
        "sets_per_user": SETS_PER_USER,
        "candidates": N_CANDIDATES,
    }
    write_json(OUT_PATH, out)
    print("learning:", out["learning"]["mean_rho"], "baseline:", out["learning"]["mean_baseline"])
    print(by_bucket)
    print(f"-> {OUT_PATH}")


if __name__ == "__main__":
    main()
