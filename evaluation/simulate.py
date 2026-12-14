"""Part 2 of the evaluation: the ranking formula and its parameters (Design §6.2), simulated users.

    python -m evaluation.simulate            # results/simulation.json  (~5 minutes)
    python -m evaluation.simulate --quick    # 2 seeds, fewer users: a smoke run

World (per seed). Dishes are the real 1040 dish vectors of schema recommendation. Every dish has a
hidden quality q_d ~ N(0, 1) shared by all users, and a restaurant rating = q_d + N(0, 1) that sets
the order the backend sends. Every user has a hidden taste p_u (the mean of 3 random dish vectors,
30% of users eat no chili, plus noise). The probability that user u likes dish d is

    P(like) = sigmoid(1.5 · (z_u(cos(p_u, d)) + 0.5·q_d + η_ud)),   η_ud ~ N(0, 0.5)

where z_u standardizes the cosine over all dishes for that user, and η_ud is taste the 12-dimension
ontology cannot express. Half the users take the survey: their initial vector is p_u plus noise
with 3 dimensions left unanswered, m = 6 answers; the others start without a vector (m = 0).

Each session, every user (in random order) gets 80 random candidates in rating order, sees the top
10 of the policy (impressions: N_i, N_total), and gives a like / dislike to each shown dish with
probability 0.2 (Bernoulli of P(like)). Updates are those of RECO-04 (app/services/feedback.py):
r += β_s·w, n + 1, the user vector moves by β_u, m + 1, one vote per user in dish_stats.

Evaluation, after 0, 1, 2, 4, 7 and 10 sessions, on a fixed set of 80 candidates per user that
the policy ranks without logging anything: NDCG@10 (gain = true P(like)), Precision@10 (relevant =
in the user's top 20% of those candidates), expected like-rate of the top 10, coverage and top
concentration over all users, novelty (share of the top 10 never shown to that user), the cosine
between the user vector and p_u, the overall like rate p₀ and the share of user vectors with a
dimension outside [0, 1].

The baselines, the A/B/C ablation, the one-at-a-time sweeps and the world sensitivity are run
around config 6, the Design Ver2.0 formulas whose similarity is the one of this world (config 7 is
compared with it separately, below). New dishes: in a second world 5% of the dishes are hidden
until session 5 and then enter the candidate sets without votes; how often does each version show
them, against their share of the candidates?

The config_versions of Design Ver2.0 (5, 6, 7) run next to config 4, the version of the Ver1.1
report, with the formula options of app.services.scoring (additive mix, Wilson with virtual votes,
user vector from the mean dish clipped to [0, 1], cosine around the mean dish). For each, after the
last session, every user gives one more like and one dislike to a dish of the eval set it never
rated: how often does that first feedback move the dish the wrong way? Version 7 changes the
similarity, and the true taste above is itself a similarity (the plain cosine), so 7 against 6 is
also run in worlds whose true taste is the centered cosine or the Euclidean distance.
"""

import argparse
import sys
import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from app.services import scoring
from evaluation.common import RESULTS_DIR, load_dishes, mean_ci, write_json

OUT_PATH = RESULTS_DIR / "simulation.json"
SENSITIVITY_PATH = RESULTS_DIR / "simulation_sensitivity.json"
CHECKPOINTS = (0, 1, 2, 4, 7, 10)
TOP_K = 10
N_CANDIDATES = 80
ENGAGE = 0.2


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str = "algo"  # algo | random | rating | oracle
    beta_u: float = 0.03
    beta_s: float = 0.03
    k: float = 5
    k_prime: float = 5
    z: float = 1.96
    gamma: float = 0.0
    norm: str = "minmax"  # minmax | shift | raw | centered (MinMax of the cosine around μ)
    # Design Ver2.0 options; the defaults are configs 1-5.
    mix: str = scoring.MIX_CONVEX
    community: str = scoring.COMMUNITY_WILSON
    prior_strength: float = 0.0
    start: str = scoring.START_ZERO
    clip: bool = False


CONFIG_1 = Policy("config 1 (γ = 0)")
# algorithm_configs of migrations 0006-0009. Config 4 ranks like config 2 here: its conversation
# floor only acts on Agent requests (conversation_floor below).
CONFIG_4 = Policy("config 4 (Ver1.1 report)", gamma=0.1)
CONFIG_5 = Policy("config 5", beta_u=0.1, beta_s=20, k=1, k_prime=3, gamma=0.05)
CONFIG_6 = replace(
    CONFIG_5,
    name="config 6",
    beta_s=1,
    mix=scoring.MIX_ADDITIVE,
    community=scoring.COMMUNITY_WILSON_PRIOR,
    prior_strength=4,
    start=scoring.START_DISH_MEAN,
    clip=True,
)
CONFIG_7 = replace(CONFIG_6, name="config 7", norm="centered")
VERSIONS = [CONFIG_4, CONFIG_5, CONFIG_6, CONFIG_7]
TRUTHS = ("cosine", "centered", "euclid")
# Ablation of config 6: (A) community only, (B) + Personalized, (C) + UCB = config 6.
ABLATION_A = replace(CONFIG_6, name="(A) Wilson with virtual votes only", k_prime=1e12)
ABLATION_B = replace(CONFIG_6, name="(B) A + Personalized (γ = 0)", gamma=0.0)
ABLATION_C = replace(CONFIG_6, name="(C) B + UCB γ = 0.05 = config 6")
NEW_SHARE = 0.05
NEW_RELEASE = 5


def policies() -> tuple[list[Policy], dict[str, list[Policy]]]:
    """Baselines and ablation (the reference is C = config 6), then the sweeps around config 6."""
    baselines = [
        Policy("Random", kind="random"),
        Policy("Backend order (restaurant rating)", kind="rating"),
        ABLATION_A,
        ABLATION_B,
        ABLATION_C,
        CONFIG_7,
        Policy("Oracle (true taste)", kind="oracle"),
    ]
    c6 = CONFIG_6
    sweeps = {
        "beta_u": [replace(c6, name=f"β_u = {v}", beta_u=v) for v in (0.03, 0.05, 0.1, 0.2)],
        "beta_s": [replace(c6, name=f"β_s = {v}", beta_s=v) for v in (0.3, 1, 3)],
        "k": [replace(c6, name=f"k = {v}", k=v) for v in (1, 3, 5)],
        "k_prime": [replace(c6, name=f"k' = {v}", k_prime=v) for v in (1, 3, 5, 10)],
        "z": [replace(c6, name=f"z = {v}", z=v) for v in (1.64, 1.96, 2.58)],
        "prior_strength": [replace(c6, name=f"a = {v}", prior_strength=v) for v in (1, 4, 10)],
        "gamma": [replace(c6, name=f"γ = {v}", gamma=v) for v in (0, 0.05, 0.1, 0.2)],
    }
    return baselines, sweeps


# ---------------------------------------------------------------- world


@dataclass
class World:
    dishes: np.ndarray  # (D, 12)
    rating: np.ndarray  # (D,)
    p_like: np.ndarray  # (U, D)
    taste: np.ndarray  # (U, 12) hidden p_u
    survey_vec: list[np.ndarray | None]
    survey_m: np.ndarray  # (U,)
    sessions: np.ndarray  # (T, U, C) candidate ids in rating order
    eval_sets: np.ndarray  # (U, C)
    relevant: np.ndarray  # (U, C) bool: top 20% of the eval set by P(like)
    order_seed: int
    center: np.ndarray  # (12,) μ, the mean dish vector
    new: np.ndarray | None = None  # (D,) bool: dishes hidden until session NEW_RELEASE


def _rating_order(ids: np.ndarray, rating: np.ndarray) -> np.ndarray:
    return ids[np.argsort(-rating[ids], kind="stable")]


def make_world(
    dishes: np.ndarray,
    users: int,
    sessions: int,
    seed: int,
    quality_weight: float = 0.5,
    truth: str = "cosine",
    new_share: float = 0.0,
) -> World:
    """`truth`: the similarity behind P(like): "cosine" (the report's world), "centered" (cosine
    around the mean dish) or "euclid" (minus the Euclidean distance). `new_share`: share of the
    dishes that stay out of the candidate sets before session NEW_RELEASE (new dishes)."""
    rng = np.random.default_rng(seed)
    d_count = len(dishes)
    quality = rng.normal(0, 1, d_count)
    rating = quality + rng.normal(0, 1, d_count)

    taste = np.array([dishes[rng.choice(d_count, 3, replace=False)].mean(0) for _ in range(users)])
    no_chili = rng.random(users) < 0.3
    taste[no_chili, 5] = 0.0
    taste = np.clip(taste + rng.normal(0, 0.1, taste.shape), 0, 1)

    center = dishes.mean(0)
    if truth == "euclid":
        cos = -np.linalg.norm(taste[:, None, :] - dishes[None, :, :], axis=2)
    else:
        shift = center if truth == "centered" else 0.0
        d_vec, t_vec = dishes - shift, taste - shift
        unit_d = d_vec / np.linalg.norm(d_vec, axis=1, keepdims=True)
        unit_t = t_vec / np.maximum(np.linalg.norm(t_vec, axis=1, keepdims=True), 1e-9)
        cos = unit_t @ unit_d.T
    z = (cos - cos.mean(1, keepdims=True)) / cos.std(1, keepdims=True)
    utility = z + quality_weight * quality[None, :] + rng.normal(0, 0.5, cos.shape)
    p_like = 1 / (1 + np.exp(-1.5 * utility))

    survey_vec: list[np.ndarray | None] = []
    survey_m = np.zeros(users, dtype=int)
    for u in range(users):
        if rng.random() < 0.5:
            vec = np.clip(taste[u] + rng.normal(0, 0.15, 12), 0, 1)
            vec[rng.choice(12, 3, replace=False)] = 0.0
            survey_vec.append(vec if vec.any() else None)
            survey_m[u] = 6
        else:
            survey_vec.append(None)

    new = rng.random(d_count) < new_share if new_share else None
    old_ids = np.arange(d_count) if new is None else np.where(~new)[0]
    session_sets = np.empty((sessions, users, N_CANDIDATES), dtype=int)
    for t in range(sessions):
        pool = old_ids if t < NEW_RELEASE else np.arange(d_count)
        for u in range(users):
            ids = rng.choice(pool, N_CANDIDATES, replace=False)
            session_sets[t, u] = _rating_order(ids, rating)
    eval_sets = np.empty((users, N_CANDIDATES), dtype=int)
    relevant = np.zeros((users, N_CANDIDATES), dtype=bool)
    for u in range(users):
        ids = _rating_order(rng.choice(d_count, N_CANDIDATES, replace=False), rating)
        eval_sets[u] = ids
        cut = np.quantile(p_like[u, ids], 0.8)
        relevant[u] = p_like[u, ids] >= cut
    return World(
        dishes,
        rating,
        p_like,
        taste,
        survey_vec,
        survey_m,
        session_sets,
        eval_sets,
        relevant,
        seed + 1000,
        center,
        new,
    )


# ---------------------------------------------------------------- state and ranking


class State:
    def __init__(self, world: World) -> None:
        users, d_count = world.p_like.shape
        self.vec = np.zeros((users, 12))
        self.has_vec = np.zeros(users, dtype=bool)
        for u, v in enumerate(world.survey_vec):
            if v is not None:
                self.vec[u] = v
                self.has_vec[u] = True
        self.m = world.survey_m.astype(float).copy()
        self.n_total = np.zeros(users)
        self.raw = np.zeros((users, d_count))
        self.inter = np.zeros((users, d_count))
        self.shown = np.zeros((users, d_count))
        self.vote = np.zeros((users, d_count), dtype=np.int8)
        self.likes = np.zeros(d_count)
        self.dislikes = np.zeros(d_count)


def wilson(likes: np.ndarray, dislikes: np.ndarray, z: float) -> np.ndarray:
    n = likes + dislikes
    out = np.zeros_like(n, dtype=float)
    mask = n > 0
    if mask.any():
        nn = n[mask]
        p = likes[mask] / nn
        centre = p + z * z / (2 * nn)
        margin = z * np.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn))
        out[mask] = (centre - margin) / (1 + z * z / nn)
    return out


def prior_rate(state: State) -> float:
    """p₀ = likes / votes over every dish (scoring.overall_like_rate)."""
    votes = state.likes.sum() + state.dislikes.sum()
    return 0.5 if votes == 0 else float(state.likes.sum() / votes)


def recommend_scores(
    world: World,
    state: State,
    policy: Policy,
    u: int,
    cand: np.ndarray,
    vector: np.ndarray | None = None,
    m: float | None = None,
) -> np.ndarray:
    """Recommend score of each candidate (scoring.rank_candidates, vectorized)."""
    vec = vector if vector is not None else (state.vec[u] if state.has_vec[u] else None)
    m = state.m[u] if m is None else m
    if vec is not None and np.linalg.norm(vec) > 0:
        v = world.dishes[cand]
        if policy.norm == "centered":
            v, vec = v - world.center, vec - world.center
        norms = np.linalg.norm(v, axis=1) * np.linalg.norm(vec)
        # A vector equal to μ has no centered cosine: Explicit 0, as for a dish without a vector.
        known = norms > 0
        cos = np.where(known, v @ vec / np.where(known, norms, 1), 0.0)
        if policy.norm in ("minmax", "centered"):
            if not known.any():
                explicit = np.zeros(len(cand))
            else:
                lo, hi = cos[known].min(), cos[known].max()
                spread = (cos - lo) / (hi - lo) if hi > lo else np.full_like(cos, 0.5)
                explicit = np.where(known, spread, 0.0)
        elif policy.norm == "shift":
            explicit = (cos + 1) / 2
        else:
            explicit = cos
    else:
        explicit = np.zeros(len(cand))
    n = state.inter[u, cand]
    alpha = n / (n + policy.k)
    raw = state.raw[u, cand]
    implicit = 0.5 + 0.5 * raw / (1 + np.abs(raw))
    if policy.mix == scoring.MIX_ADDITIVE:
        personalized = np.clip(explicit + alpha * (2 * implicit - 1), 0, 1)
    else:
        personalized = (1 - alpha) * explicit + alpha * implicit
    if policy.community == scoring.COMMUNITY_WILSON_PRIOR:
        a, p0 = policy.prior_strength, prior_rate(state)
        w = wilson(state.likes[cand] + a * p0, state.dislikes[cand] + a * (1 - p0), policy.z)
    else:
        w = wilson(state.likes[cand], state.dislikes[cand], policy.z)
    delta = m / (m + policy.k_prime)
    final = delta * personalized + (1 - delta) * w
    if policy.gamma:
        e = np.sqrt(np.log(state.n_total[u] + 1) / (state.shown[u, cand] + 1))
        exploration = e / (1 + e)
        return (1 - policy.gamma) * final + policy.gamma * exploration
    return final


def top_k(
    world: World,
    state: State,
    policy: Policy,
    u: int,
    cand: np.ndarray,
    rng: np.random.Generator,
    **kwargs,
) -> np.ndarray:
    if policy.kind == "random":
        return rng.permutation(cand)[:TOP_K]
    if policy.kind == "rating":
        return cand[:TOP_K]
    if policy.kind == "oracle":
        return cand[np.argsort(-world.p_like[u, cand], kind="stable")[:TOP_K]]
    scores = recommend_scores(world, state, policy, u, cand, **kwargs)
    return cand[np.argsort(-scores, kind="stable")[:TOP_K]]


def apply_feedback(world: World, state: State, policy: Policy, u: int, d: int, w: int) -> None:
    """RECO-04 (app/services/feedback.py) for one like (w = 1) or dislike (w = −1)."""
    state.raw[u, d] += policy.beta_s * w
    state.inter[u, d] += 1
    if state.has_vec[u]:
        old = state.vec[u]
    elif policy.start == scoring.START_DISH_MEAN:
        old = world.center
    else:
        old = np.zeros(12)
    new = old + policy.beta_u * w * (world.dishes[d] - old)
    if policy.clip:
        new = np.clip(new, 0, 1)
    state.has_vec[u] = bool(new.any())
    state.vec[u] = new
    state.m[u] += 1
    prev = int(state.vote[u, d])
    if prev != w:
        state.likes[d] += int(w == 1) - int(prev == 1)
        state.dislikes[d] += int(w == -1) - int(prev == -1)
        state.vote[u, d] = w


# ---------------------------------------------------------------- metrics


def evaluate(world: World, state: State, policy: Policy, rng: np.random.Generator) -> dict:
    users = world.p_like.shape[0]
    discounts = 1 / np.log2(np.arange(2, TOP_K + 2))
    ndcg, prec, like_rate, novelty, liked, appearances = [], [], [], [], [], []
    for u in range(users):
        cand = world.eval_sets[u]
        top = top_k(world, state, policy, u, cand, rng)
        gains = world.p_like[u, top]
        ideal = np.sort(world.p_like[u, cand])[::-1][:TOP_K]
        ndcg.append(float(gains @ discounts / (ideal @ discounts)))
        rel = dict(zip(cand.tolist(), world.relevant[u].tolist(), strict=True))
        prec.append(float(np.mean([rel[d] for d in top.tolist()])))
        like_rate.append(float(gains.mean()))
        novelty.append(float(np.mean(state.shown[u, top] == 0)))
        liked.append(float(np.mean(state.vote[u, top] == 1)))
        appearances.extend(top.tolist())
    surveyed = world.survey_m > 0
    ndcg_arr = np.array(ndcg)
    counts = np.bincount(appearances, minlength=len(world.dishes))
    with_vec = np.where(state.has_vec)[0]
    convergence = [
        float(
            state.vec[u]
            @ world.taste[u]
            / (np.linalg.norm(state.vec[u]) * np.linalg.norm(world.taste[u]))
        )
        for u in with_vec
    ]
    return {
        "ndcg@10": float(np.mean(ndcg)),
        "ndcg@10_survey": float(ndcg_arr[surveyed].mean()),
        "ndcg@10_no_survey": float(ndcg_arr[~surveyed].mean()),
        "precision@10": float(np.mean(prec)),
        "like_rate@10": float(np.mean(like_rate)),
        "coverage@10": float((counts > 0).sum() / len(world.dishes)),
        "top_concentration": float(counts.max() / users),
        "novelty@10": float(np.mean(novelty)),
        "liked_share@10": float(np.mean(liked)),
        "convergence_cos": float(np.mean(convergence)) if convergence else float("nan"),
        "p0": prior_rate(state),
        "vectors_out_of_range": float(
            np.mean([(state.vec[u] < 0).any() or (state.vec[u] > 1).any() for u in with_vec])
        )
        if len(with_vec)
        else 0.0,
    }


def run_policy(world: World, policy: Policy, sessions: int) -> dict[str, Any]:
    rng = np.random.default_rng(world.order_seed)
    state = State(world)
    users = world.p_like.shape[0]
    curve = {0: evaluate(world, state, policy, rng)}
    likes = feedbacks = 0
    new_in_cand = new_in_top = cand_count = top_count = 0
    for t in range(sessions):
        for u in rng.permutation(users):
            top = top_k(world, state, policy, u, world.sessions[t, u], rng)
            if world.new is not None and t >= NEW_RELEASE:
                new_in_cand += int(world.new[world.sessions[t, u]].sum())
                new_in_top += int(world.new[top].sum())
                cand_count += N_CANDIDATES
                top_count += len(top)
            state.shown[u, top] += 1
            state.n_total[u] += len(top)
            for d in top:
                if rng.random() < ENGAGE:
                    w = 1 if rng.random() < world.p_like[u, d] else -1
                    likes += w == 1
                    feedbacks += 1
                    apply_feedback(world, state, policy, u, int(d), w)
        if t + 1 in CHECKPOINTS:
            curve[t + 1] = evaluate(world, state, policy, rng)
    curve[sessions]["online_like_rate"] = likes / feedbacks if feedbacks else float("nan")
    curve[sessions]["feedback_per_user"] = feedbacks / users
    if world.new is not None and new_in_cand:
        # 1 = a new dish reaches the top 10 as often as an average candidate; 0 = never.
        curve[sessions]["new_exposure"] = (new_in_top / top_count) / (new_in_cand / cand_count)
        votes = state.likes[world.new].sum() + state.dislikes[world.new].sum()
        curve[sessions]["new_votes_per_dish"] = float(votes / world.new.sum())
    return {"curve": curve, "state": state}


def _rank_of(
    world: World, state: State, policy: Policy, u: int, cand: np.ndarray, position: int
) -> int:
    order = np.argsort(-recommend_scores(world, state, policy, u, cand), kind="stable")
    return int(np.where(order == position)[0][0])


def first_feedback(world: World, state: State, policy: Policy, seed: int) -> dict[str, float]:
    """Share of first likes that move the dish down, and of first dislikes that move it up.

    On the state after the last session, each user gives one like, then (from the same state) one
    dislike, to a dish of their eval set they never rated; the dish's rank in the eval set is
    compared before and after. The state is restored after each feedback."""
    rng = np.random.default_rng(seed + 99)
    users = world.p_like.shape[0]
    wrong = {1: 0, -1: 0}
    total = 0
    for u in range(users):
        cand = world.eval_sets[u]
        fresh = cand[state.inter[u, cand] == 0]
        if not len(fresh):
            continue
        d = int(rng.choice(fresh))
        position = int(np.where(cand == d)[0][0])

        before = _rank_of(world, state, policy, u, cand, position)
        saved = (
            state.vec[u].copy(),
            bool(state.has_vec[u]),
            float(state.m[u]),
            float(state.raw[u, d]),
            float(state.inter[u, d]),
            int(state.vote[u, d]),
            float(state.likes[d]),
            float(state.dislikes[d]),
        )
        for w in (1, -1):
            apply_feedback(world, state, policy, u, d, w)
            after = _rank_of(world, state, policy, u, cand, position)
            wrong[w] += after > before if w == 1 else after < before
            (
                state.vec[u],
                state.has_vec[u],
                state.m[u],
                state.raw[u, d],
                state.inter[u, d],
                state.vote[u, d],
                state.likes[d],
                state.dislikes[d],
            ) = saved
        total += 1
    return {
        "like_moves_down": wrong[1] / total if total else float("nan"),
        "dislike_moves_up": wrong[-1] / total if total else float("nan"),
        "users": total,
    }


def conversation_floor(world: World, mature: State, seed: int) -> dict[str, float]:
    """conversation_m_min (configs 3-7): a request with a conversation vector uses max(m, m_min).

    New users (no survey, no feedback) state their taste in the Agent conversation: the vector is
    p_u plus noise. Wilson is that of a mature system (after the config 6 run). NDCG@10 of that one
    request on the user's eval set, for each floor, ranked with config 6."""
    rng = np.random.default_rng(seed + 77)
    users = world.p_like.shape[0]
    discounts = 1 / np.log2(np.arange(2, TOP_K + 2))
    fresh = State(world)
    fresh.likes, fresh.dislikes = mature.likes, mature.dislikes
    out = {}
    stated = [np.clip(world.taste[u] + rng.normal(0, 0.15, 12), 0, 1) for u in range(users)]
    for floor in (0, 2, 5, 10):
        scores = []
        for u in range(users):
            cand = world.eval_sets[u]
            top = top_k(
                world, fresh, CONFIG_6, u, cand, rng, vector=stated[u], m=float(max(0, floor))
            )
            ideal = np.sort(world.p_like[u, cand])[::-1][:TOP_K]
            scores.append(float(world.p_like[u, top] @ discounts / (ideal @ discounts)))
        out[str(floor)] = float(np.mean(scores))
    return out


# ---------------------------------------------------------------- self-check


def self_check(dishes: np.ndarray) -> None:
    """The vectorized scores must give the ranking of app.services.scoring.rank_candidates."""
    for policy in (Policy("check", gamma=0.1), CONFIG_5, CONFIG_6, CONFIG_7):
        _self_check(dishes, policy)
    print("self-check: vectorized scores == app.services.scoring.rank_candidates (configs 1, 5-7)")


def _self_check(dishes: np.ndarray, policy: Policy) -> None:
    world = make_world(dishes, users=5, sessions=1, seed=123)
    rng = np.random.default_rng(5)
    state = State(world)
    # A user without a vector, so the first feedback starts it (zero or the mean dish).
    state.has_vec[0] = False
    state.vec[0] = 0.0
    first = int(rng.integers(len(dishes)))
    expected = scoring.move_user_vector(
        None,
        world.dishes[first].tolist(),
        policy.beta_u,
        -1,
        start=world.center.tolist() if policy.start == scoring.START_DISH_MEAN else None,
        clip=policy.clip,
    )
    apply_feedback(world, state, policy, 0, first, -1)
    if expected is None or not np.allclose(state.vec[0], expected, atol=1e-12):
        raise SystemExit(f"self-check failed ({policy.name}): user vector update differs")
    for _ in range(200):
        u, d = int(rng.integers(5)), int(rng.integers(len(dishes)))
        apply_feedback(world, state, policy, u, d, 1 if rng.random() < 0.6 else -1)
        state.shown[u, d] += 1
        state.n_total[u] += 1
    for u in range(5):
        cand = world.eval_sets[u]
        ours = recommend_scores(world, state, policy, u, cand)
        candidates = [
            scoring.Candidate(
                dish_id=int(d),
                vector=world.dishes[d].tolist(),
                like_count=int(state.likes[d]),
                dislike_count=int(state.dislikes[d]),
                implicit=scoring.implicit_score(float(state.raw[u, d])),
                interaction_count=int(state.inter[u, d]),
                shown_count=int(state.shown[u, d]),
            )
            for d in cand
        ]
        user = scoring.UserState(
            vector=state.vec[u].tolist() if state.has_vec[u] else None,
            m=int(state.m[u]),
            n_total=int(state.n_total[u]),
        )
        params = scoring.Params(
            k=policy.k,
            k_prime=policy.k_prime,
            z=policy.z,
            gamma=policy.gamma,
            personalized_mix=policy.mix,
            community=policy.community,
            prior_strength=policy.prior_strength,
            explicit_norm=scoring.NORM_CENTERED_MINMAX
            if policy.norm == "centered"
            else scoring.NORM_MINMAX,
        )
        prior = scoring.overall_like_rate(int(state.likes.sum()), int(state.dislikes.sum()))
        ranked = scoring.rank_candidates(candidates, user, params, prior, world.center.tolist())
        theirs = {c.dish_id: c.recommend for c in ranked}
        diff = max(abs(theirs[int(d)] - s) for d, s in zip(cand, ours, strict=True))
        if diff > 1e-9:
            raise SystemExit(f"self-check failed ({policy.name}): max score difference {diff}")
        order = cand[np.argsort(-ours, kind="stable")]
        if [c.dish_id for c in ranked] != order.tolist():
            raise SystemExit(f"self-check failed ({policy.name}): ranking differs")


# ---------------------------------------------------------------- world sensitivity


def sensitivity(dishes: np.ndarray, seeds: int, sessions: int) -> None:
    """Do the conclusions depend on the simulated world? Two assumptions matter most: how much of
    a like comes from the dish's shared quality (quality_weight; 0 = taste only) and how many users
    feed Wilson (30 = a small pilot, 300 = the main run). Paired ΔNDCG / ΔCoverage vs config 6."""
    chosen = [
        Policy("Backend order (restaurant rating)", kind="rating"),
        ABLATION_A,
        ABLATION_B,
        ABLATION_C,
        replace(CONFIG_6, name="k' = 10", k_prime=10),
        CONFIG_7,
    ]
    reference = ABLATION_C.name
    out: dict[str, Any] = {
        "policies": [p.name for p in chosen],
        "reference": reference,
        "seeds": seeds,
        "worlds": [],
    }
    started = time.perf_counter()
    for users in (30, 300):
        for weight in (0.0, 0.5, 1.0):
            runs: dict[str, list[dict]] = {p.name: [] for p in chosen}
            for seed in range(seeds):
                world = make_world(dishes, users, sessions, seed, quality_weight=weight)
                for policy in chosen:
                    runs[policy.name].append(run_policy(world, policy, sessions)["curve"][sessions])
            entry = {"users": users, "quality_weight": weight, "policies": {}}
            for name, finals in runs.items():
                entry["policies"][name] = {
                    "ndcg@10": mean_ci([f["ndcg@10"] for f in finals]),
                    "coverage@10": mean_ci([f["coverage@10"] for f in finals]),
                    "delta_ndcg": mean_ci(
                        [
                            f["ndcg@10"] - r["ndcg@10"]
                            for f, r in zip(finals, runs[reference], strict=True)
                        ]
                    ),
                    "delta_coverage": mean_ci(
                        [
                            f["coverage@10"] - r["coverage@10"]
                            for f, r in zip(finals, runs[reference], strict=True)
                        ]
                    ),
                }
            out["worlds"].append(entry)
            print(f"users {users}, quality {weight}: done ({time.perf_counter() - started:.0f}s)")
    write_json(SENSITIVITY_PATH, out)
    print(f"-> {SENSITIVITY_PATH}")


# ---------------------------------------------------------------- main


def summarize(per_seed: list[dict]) -> dict[str, Any]:
    """{checkpoint: {metric: [mean, ci]}} over seeds."""
    out: dict[str, Any] = {}
    for checkpoint in per_seed[0]:
        out[str(checkpoint)] = {
            metric: mean_ci([run[checkpoint][metric] for run in per_seed])
            for metric in per_seed[0][checkpoint]
        }
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--users", type=int, default=300)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--sensitivity", action="store_true", help="world sensitivity only")
    args = parser.parse_args()
    if args.quick:
        args.seeds, args.users = 2, 80
    sessions = CHECKPOINTS[-1]

    import asyncio

    dishes = np.array([d.vector for d in asyncio.run(load_dishes())])
    if args.sensitivity:
        sensitivity(dishes, seeds=5, sessions=sessions)
        return
    self_check(dishes)
    baselines, sweeps = policies()
    every = baselines + [p for group in sweeps.values() for p in group] + VERSIONS
    unique: dict[str, Policy] = {}
    for p in every:  # config 6 = ablation C: one run under the version's name
        unique.setdefault(CONFIG_6.name if p == ABLATION_C else p.name, p)

    started = time.perf_counter()
    raw: dict[str, list[dict]] = {name: [] for name in unique}
    floors: list[dict[str, float]] = []
    first: dict[str, list[dict[str, float]]] = {p.name: [] for p in VERSIONS}
    for seed in range(args.seeds):
        world = make_world(dishes, args.users, sessions, seed)
        for name, policy in unique.items():
            result = run_policy(world, policy, sessions)
            raw[name].append(result["curve"])
            if policy == ABLATION_C:
                floors.append(conversation_floor(world, result["state"], seed))
            if name in first:
                first[name].append(first_feedback(world, result["state"], policy, seed))
        print(f"seed {seed + 1}/{args.seeds} done ({time.perf_counter() - started:.0f}s)")

    # New dishes (module docstring): the versions in a world where 5% of the dishes come late.
    new_runs: dict[str, list[dict]] = {p.name: [] for p in VERSIONS}
    for seed in range(args.seeds):
        world = make_world(dishes, args.users, sessions, seed, new_share=NEW_SHARE)
        for policy in VERSIONS:
            new_runs[policy.name].append(run_policy(world, policy, sessions)["curve"][sessions])
    print(f"new dishes done ({time.perf_counter() - started:.0f}s)")

    # Config 7 against config 6 when the true taste is another similarity (module docstring).
    truth_runs: dict[str, dict[str, list[dict]]] = {}
    for truth in TRUTHS:
        truth_runs[truth] = {CONFIG_6.name: [], CONFIG_7.name: []}
        for seed in range(args.seeds):
            world = make_world(dishes, args.users, sessions, seed, truth=truth)
            for policy in (CONFIG_6, CONFIG_7):
                truth_runs[truth][policy.name].append(
                    run_policy(world, policy, sessions)["curve"][sessions]
                )
        print(f"truth {truth} done ({time.perf_counter() - started:.0f}s)")

    # Ablation C is config 6: one run under both names.
    raw[ABLATION_C.name] = raw[CONFIG_6.name]
    # Paired with config 6 on the same worlds: the spread between worlds cancels out.
    reference = ABLATION_C.name
    final_cp = sessions
    paired = {}
    for name, curves in raw.items():
        paired[name] = {
            metric: mean_ci(
                [
                    c[final_cp][metric] - r[final_cp][metric]
                    for c, r in zip(curves, raw[reference], strict=True)
                ]
            )
            for metric in (
                "ndcg@10",
                "precision@10",
                "like_rate@10",
                "coverage@10",
                "novelty@10",
                "top_concentration",
                "liked_share@10",
            )
        }

    def paired_final(a: str, b: str, metric: str) -> list[float]:
        return mean_ci(
            [x[final_cp][metric] - y[final_cp][metric] for x, y in zip(raw[a], raw[b], strict=True)]
        )

    ablation = {
        "A - B": {
            m: paired_final(ABLATION_A.name, ABLATION_B.name, m) for m in ("ndcg@10", "coverage@10")
        },
        "C - B": {
            m: paired_final(ABLATION_C.name, ABLATION_B.name, m)
            for m in ("ndcg@10", "coverage@10", "novelty@10")
        },
    }
    new_dishes = {
        name: {
            "new_exposure": mean_ci([r["new_exposure"] for r in runs]),
            "new_votes_per_dish": mean_ci([r["new_votes_per_dish"] for r in runs]),
            "ndcg@10": mean_ci([r["ndcg@10"] for r in runs]),
        }
        for name, runs in new_runs.items()
    }
    new_dishes_paired_vs_config_4 = {
        name: mean_ci(
            [
                a["new_exposure"] - b["new_exposure"]
                for a, b in zip(runs, new_runs[CONFIG_4.name], strict=True)
            ]
        )
        for name, runs in new_runs.items()
    }
    version_metrics = (
        "ndcg@10",
        "ndcg@10_survey",
        "ndcg@10_no_survey",
        "coverage@10",
        "novelty@10",
        "convergence_cos",
    )
    paired_v4 = {
        p.name: {
            metric: mean_ci(
                [
                    c[final_cp][metric] - r[final_cp][metric]
                    for c, r in zip(raw[p.name], raw[CONFIG_4.name], strict=True)
                ]
            )
            for metric in version_metrics
        }
        for p in VERSIONS
    }
    truth_check = {
        truth: {
            "config 6": {
                metric: mean_ci([f[metric] for f in runs[CONFIG_6.name]])
                for metric in ("ndcg@10", "coverage@10")
            },
            "config 7 - config 6": {
                metric: mean_ci(
                    [
                        a[metric] - b[metric]
                        for a, b in zip(runs[CONFIG_7.name], runs[CONFIG_6.name], strict=True)
                    ]
                )
                for metric in ("ndcg@10", "ndcg@10_survey", "coverage@10", "novelty@10")
            },
        }
        for truth, runs in truth_runs.items()
    }
    out = {
        "versions": [p.name for p in VERSIONS],
        "paired_vs_config_4": paired_v4,
        "first_feedback": {
            name: {
                key: mean_ci([run[key] for run in runs])
                for key in ("like_moves_down", "dislike_moves_up")
            }
            for name, runs in first.items()
        },
        "truth_check": truth_check,
        "ablation": ablation,
        "new_dishes": new_dishes,
        "new_dishes_paired_vs_config_4": new_dishes_paired_vs_config_4,
        "new_dishes_settings": {"share": NEW_SHARE, "release_session": NEW_RELEASE},
        "paired_vs_reference": paired,
        "reference": reference,
        "settings": {
            "seeds": args.seeds,
            "users": args.users,
            "dishes": len(dishes),
            "sessions": sessions,
            "candidates": N_CANDIDATES,
            "top_k": TOP_K,
            "engage": ENGAGE,
            "checkpoints": list(CHECKPOINTS),
        },
        "baselines": [p.name for p in baselines],
        "sweeps": {group: [p.name for p in items] for group, items in sweeps.items()},
        "results": {name: summarize(curves) for name, curves in raw.items()},
        "conversation_floor": {floor: mean_ci([f[floor] for f in floors]) for floor in floors[0]},
        "conversation_floor_paired_vs_0": {
            floor: mean_ci([f[floor] - f["0"] for f in floors]) for floor in floors[0]
        },
        "runtime_s": time.perf_counter() - started,
    }
    write_json(OUT_PATH, out)
    final = str(sessions)
    for name in out["results"]:
        r = out["results"][name][final]
        print(
            f"{name:42s} ndcg {r['ndcg@10'][0]:.4f}±{r['ndcg@10'][1]:.4f}"
            f" cov {r['coverage@10'][0]:.3f} nov {r['novelty@10'][0]:.3f}"
        )
    print("conversation floor:", out["conversation_floor"])
    print("ablation:", out["ablation"])
    print("new dishes:", {k: v["new_exposure"] for k, v in out["new_dishes"].items()})
    for name in out["versions"]:
        d, f = out["paired_vs_config_4"][name], out["first_feedback"][name]
        print(
            f"{name:26s} vs config 4: ndcg {d['ndcg@10'][0]:+.3f} cov {d['coverage@10'][0]:+.3f};"
            f" like moves down {f['like_moves_down'][0]:.3f},"
            f" dislike moves up {f['dislike_moves_up'][0]:.3f}"
        )
    for truth, t in out["truth_check"].items():
        print(f"truth {truth}: config 7 - config 6 {t['config 7 - config 6']}")
    print(f"-> {OUT_PATH}")


if __name__ == "__main__":
    main()
