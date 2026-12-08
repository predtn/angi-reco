"""Scores of Recommendation_System_Design §3, as pure functions.

Explicit     = MinMax of cosine(User, Dish)            "minmax_cosine" (versions 1-6)  (§3.2)
             = MinMax of cosine(User − μ, Dish − μ)   "centered_minmax_cosine" (version 7)
Personalized = (1 − α)·Explicit + α·Implicit          mix "convex" (versions 1-5)     (§3.2)
             = clip(Explicit + α·(2·Implicit − 1))    mix "additive" (version 6)
Community    = Wilson(likes, dislikes)                 "wilson" (versions 1-5)         (§3.3)
             = Wilson(likes + a·p₀, dislikes + a·(1 − p₀))   "wilson_prior" (version 6)
Final        = Δ·Personalized + (1 − Δ)·Community                                     (§3.3)
Recommend    = (1 − γ)·Final + γ·Exploration                                          (§3.4)

Ranking is a stable sort on Recommend, so ties keep the order the backend sent (restaurant rating,
then like_count; §3.6).

RECO-04 updates the inputs after each like / dislike with implicit_score and move_user_vector.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MIX_CONVEX, MIX_ADDITIVE = "convex", "additive"
COMMUNITY_WILSON, COMMUNITY_WILSON_PRIOR = "wilson", "wilson_prior"
START_ZERO, START_DISH_MEAN = "zero", "dish_mean"
NORM_MINMAX, NORM_CENTERED_MINMAX = "minmax_cosine", "centered_minmax_cosine"


@dataclass(frozen=True)
class Params:
    """algorithm_configs.params of the active config_version (§3.5)."""

    k: float
    k_prime: float
    z: float
    gamma: float
    # Floor on m for a conversation vector (config_version 3); 0 = no floor (versions 1 and 2).
    conversation_m_min: int = 0
    # Version 6 (§3.2, §3.3); the defaults are what versions 1-5 do.
    personalized_mix: str = MIX_CONVEX
    community: str = COMMUNITY_WILSON
    # a: how many votes at the overall like rate p₀ every dish starts with ("wilson_prior").
    prior_strength: float = 0.0
    # Version 7 (§3.2): cosine around the mean dish vector μ instead of around 0.
    explicit_norm: str = NORM_MINMAX

    @classmethod
    def from_config(cls, params: Mapping[str, Any]) -> "Params":
        return cls(
            k=float(params["k"]),
            k_prime=float(params["k_prime"]),
            z=float(params["z"]),
            gamma=float(params["gamma"]),
            conversation_m_min=int(params.get("conversation_m_min", 0)),
            personalized_mix=str(params.get("personalized_mix", MIX_CONVEX)),
            community=str(params.get("community", COMMUNITY_WILSON)),
            prior_strength=float(params.get("prior_strength", 0)),
            explicit_norm=str(params.get("explicit_norm", NORM_MINMAX)),
        )

    @property
    def centered(self) -> bool:
        """True when Explicit needs the mean dish vector μ (rank_candidates' `center`)."""
        return self.explicit_norm == NORM_CENTERED_MINMAX


@dataclass(frozen=True)
class LearningParams:
    """The RECO-04 part of algorithm_configs.params (§3.2)."""

    beta_u: float
    beta_s: float
    # Where a user without a vector starts: the zero vector (versions 1-5) or the mean dish vector.
    user_vector_start: str = START_ZERO
    # Keep every dimension of the user vector in [0, 1], the ontology's range (version 6).
    clip_user_vector: bool = False

    @classmethod
    def from_config(cls, params: Mapping[str, Any]) -> "LearningParams":
        return cls(
            beta_u=float(params["beta_u"]),
            beta_s=float(params["beta_s"]),
            user_vector_start=str(params.get("user_vector_start", START_ZERO)),
            clip_user_vector=bool(params.get("clip_user_vector", False)),
        )


@dataclass(frozen=True)
class UserState:
    """None vector = no Explicit; m = survey answers + likes/dislikes; n_total = N_total."""

    vector: Sequence[float] | None
    m: int
    n_total: int


@dataclass(frozen=True)
class Candidate:
    """One candidate dish known to reco, in the order the backend sent it."""

    dish_id: int
    # None while the vector is pending or failed: Explicit = 0 (§3.6)
    vector: Sequence[float] | None
    like_count: int
    dislike_count: int
    # From user_dish_scores; a missing row means Implicit 0.5, n = 0, N_i = 0
    implicit: float = 0.5
    interaction_count: int = 0
    shown_count: int = 0


@dataclass(frozen=True)
class ScoredCandidate:
    dish_id: int
    rank: int
    cosine: float | None
    explicit: float
    implicit: float
    alpha: float
    personalized: float
    wilson: float
    final: float
    exploration: float
    recommend: float


def effective_m(m: int, has_conversation_vector: bool, conversation_m_min: int) -> int:
    """m used in Δ = m / (m + k′).

    A taste stated in the Agent conversation is the user's intent for this request, so it is
    trusted even before any survey answer or like: with a conversation vector, m is raised to
    `conversation_m_min` (Δ = 0.5 for a new user with the floor 5 and k′ = 5). Users already
    above the floor keep their m. The floor is per request; it is never stored or added to m.
    """
    if has_conversation_vector:
        return max(m, conversation_m_min)
    return m


def wilson_lower_bound(likes: float, dislikes: float, z: float) -> float:
    """Pooled Wilson Score (§3.3); 0 for a dish without votes."""
    n = likes + dislikes
    if n == 0:
        return 0.0
    p = likes / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / (1 + z * z / n)


def wilson_with_prior(likes: int, dislikes: int, z: float, a: float, prior_rate: float) -> float:
    """Wilson lower bound with a virtual votes at the overall like rate p₀ (§3.3, version 6).

    Wilson stays cautious with few votes, but a dish without votes no longer scores 0, the score of
    a dish everybody disliked: it starts at Wilson(a·p₀, a·(1 − p₀)), and its own votes take over
    as they come."""
    return wilson_lower_bound(likes + a * prior_rate, dislikes + a * (1 - prior_rate), z)


def overall_like_rate(likes: int, dislikes: int) -> float:
    """p₀ = likes / votes over every dish; 0.5 (no opinion) while nobody has voted."""
    votes = likes + dislikes
    return 0.5 if votes == 0 else likes / votes


def community_score(candidate: Candidate, params: Params, prior_rate: float) -> float:
    if params.community == COMMUNITY_WILSON_PRIOR:
        return wilson_with_prior(
            candidate.like_count,
            candidate.dislike_count,
            params.z,
            params.prior_strength,
            prior_rate,
        )
    return wilson_lower_bound(candidate.like_count, candidate.dislike_count, params.z)


def personalized_score(explicit: float, implicit: float, alpha: float, mix: str) -> float:
    """§3.2. "convex" moves the score towards Implicit, which pulls a liked dish down whenever its
    Explicit is above Implicit. "additive" adds α·(2·Implicit − 1): a like (Implicit > 0.5) can only
    raise the score, a dislike only lower it, and no feedback (0.5) leaves Explicit as it is."""
    if mix == MIX_ADDITIVE:
        return min(1.0, max(0.0, explicit + alpha * (2 * implicit - 1)))
    return (1 - alpha) * explicit + alpha * implicit


def exploration_score(n_total: int, n_i: int) -> float:
    """UCB with ln(N_total + 1), squashed by SoftSign+ (§3.4)."""
    raw = math.sqrt(math.log(n_total + 1) / (n_i + 1))
    return raw / (1 + raw)


def centered_cosine(
    a: Sequence[float], b: Sequence[float], center: Sequence[float]
) -> float | None:
    """cosine(a − μ, b − μ) (§3.2, version 7).

    Every ontology vector lies in [0, 1]¹², so plain cosines share the direction of the average
    dish and crowd into 0.45-0.99: a broth noodle and a broken-rice plate look alike. Measured from
    μ, a cosine compares how a dish differs from the average dish with how the user's taste
    differs from it (adjusted cosine). None when either vector equals μ."""
    return cosine(
        [float(x) - float(m) for x, m in zip(a, center, strict=True)],
        [float(y) - float(m) for y, m in zip(b, center, strict=True)],
    )


def cosine(a: Sequence[float], b: Sequence[float]) -> float | None:
    """None when either vector is zero (cosine is undefined; stored vectors are never zero)."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return None if norm == 0 else dot / norm


def minmax_explicit(cosines: Sequence[float | None]) -> list[float]:
    """Explicit = MinMax of the cosines over this candidate set (§3.2).

    A dish without cosine gets 0; when every cosine is equal there is no relative difference, so
    each gets 0.5."""
    known = [value for value in cosines if value is not None]
    if not known:
        return [0.0] * len(cosines)
    low, high = min(known), max(known)
    if high == low:
        return [0.0 if value is None else 0.5 for value in cosines]
    return [0.0 if value is None else (value - low) / (high - low) for value in cosines]


def rank_candidates(
    candidates: Sequence[Candidate],
    user: UserState | None,
    params: Params,
    prior_rate: float = 0.5,
    center: Sequence[float] | None = None,
) -> list[ScoredCandidate]:
    """Scores and ranks the candidates. `user` None = Guest: Explicit 0, Δ 0, no exploration, so the
    order is the community score, then the order sent (§3.6). `prior_rate` is p₀ of the
    "wilson_prior" community score (overall_like_rate); plain Wilson ignores it. `center` is the
    mean dish vector μ of "centered_minmax_cosine"; without it (no ready dish) the plain cosine is
    used."""
    if user is not None and user.vector is not None:
        user_vector = user.vector
        if params.centered and center is not None:

            def similarity(vector: Sequence[float]) -> float | None:
                return centered_cosine(user_vector, vector, center)

        else:

            def similarity(vector: Sequence[float]) -> float | None:
                return cosine(user_vector, vector)

        cosines = [
            None if candidate.vector is None else similarity(candidate.vector)
            for candidate in candidates
        ]
    else:
        cosines = [None] * len(candidates)
    explicits = minmax_explicit(cosines)

    delta = 0.0 if user is None else user.m / (user.m + params.k_prime)
    scored = []
    for candidate, cos, explicit in zip(candidates, cosines, explicits, strict=True):
        n = candidate.interaction_count if user is not None else 0
        implicit = candidate.implicit if user is not None else 0.5
        alpha = n / (n + params.k)
        personalized = personalized_score(explicit, implicit, alpha, params.personalized_mix)
        # Kept under its v1 name in the API and the logs: the community score of the version used.
        wilson = community_score(candidate, params, prior_rate)
        final = delta * personalized + (1 - delta) * wilson
        exploration = (
            0.0 if user is None else exploration_score(user.n_total, candidate.shown_count)
        )
        recommend = (1 - params.gamma) * final + params.gamma * exploration
        scored.append(
            ScoredCandidate(
                dish_id=candidate.dish_id,
                rank=0,
                cosine=cos,
                explicit=explicit,
                implicit=implicit,
                alpha=alpha,
                personalized=personalized,
                wilson=wilson,
                final=final,
                exploration=exploration,
                recommend=recommend,
            )
        )

    # sorted() is stable: equal scores keep the backend's order.
    ordered = sorted(scored, key=lambda item: item.recommend, reverse=True)
    return [
        ScoredCandidate(**{**item.__dict__, "rank": position})
        for position, item in enumerate(ordered, start=1)
    ]


# Online updates after a like / dislike (§3.2, §5.2; RECO-04).


def implicit_score(raw: float) -> float:
    """Implicit = SoftSign01(r) = 0.5 + 0.5·r / (1 + |r|), always from the raw sum r (§3.2)."""
    return 0.5 + 0.5 * raw / (1 + abs(raw))


def move_user_vector(
    user: Sequence[float] | None,
    dish: Sequence[float],
    beta_u: float,
    w: int,
    start: Sequence[float] | None = None,
    clip: bool = False,
) -> list[float] | None:
    """User_new = User_old + β_u·w·(Dish − User_old) (§3.2).

    A user without a vector starts from `start`: None is the zero vector (versions 1-5), so a first
    like gives β_u·Dish and a first dislike −β_u·Dish, a vector pointing away from every dish.
    Version 6 starts from the mean dish vector and clips every dimension to [0, 1], the ontology's
    range, so a dislike moves the taste away from the dish without leaving the space of tastes.

    Returns None instead of the zero vector, which is never stored (cosine is undefined for it).
    """
    if user is not None:
        old = [float(value) for value in user]
    elif start is not None:
        old = [float(value) for value in start]
    else:
        old = [0.0] * len(dish)
    new = [
        value + beta_u * w * (float(target) - value)
        for value, target in zip(old, dish, strict=True)
    ]
    if clip:
        new = [min(1.0, max(0.0, value)) for value in new]
    return new if any(new) else None


def mean_vector(vectors: Sequence[Sequence[float]]) -> list[float] | None:
    """The mean dish vector, where version 6 starts a user without a vector; None without dishes."""
    if not vectors:
        return None
    size = len(vectors[0])
    return [sum(float(vector[d]) for vector in vectors) / len(vectors) for d in range(size)]
