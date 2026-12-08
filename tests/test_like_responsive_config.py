"""config_version 5 (Design §3.5): a like moves the liked dish up, a dislike moves it down.

With versions 1-4 (β_s = 0.03, k = 5) one like gives Implicit ≈ 0.515, below the Explicit of most
candidates, so Personalized = (1 − α)·Explicit + α·Implicit pulled the liked dish down. Version 5
changes coefficients only. The unit tests replay RECO-04 in memory with the production scoring;
the database tests check the migration row and scripts/rebuild_learned_state.py.
"""

import random
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime

import pytest
from sqlalchemy import Connection, Engine, text

from app.services.scoring import (
    Candidate,
    Params,
    UserState,
    implicit_score,
    move_user_vector,
    rank_candidates,
)
from scripts.rebuild_learned_state import activate, rebuild_learned_state


@dataclass(frozen=True)
class Config:
    beta_u: float
    beta_s: float
    params: Params


VERSION_4 = Config(0.03, 0.03, Params(k=5, k_prime=5, z=1.96, gamma=0.1, conversation_m_min=5))
VERSION_5 = Config(0.1, 20, Params(k=1, k_prime=3, z=1.96, gamma=0.05, conversation_m_min=5))


@dataclass(frozen=True)
class Dish:
    dish_id: int
    vector: list[float]
    likes: int = 0
    dislikes: int = 0
    sum_w: int = 0  # this user's earlier feedback on the dish
    feedbacks: int = 0
    shown: int = 0


def _ranks(
    dishes: list[Dish], user: list[float], m: int, shown: int, config: Config
) -> dict[int, int]:
    candidates = [
        Candidate(
            dish_id=d.dish_id,
            vector=d.vector,
            like_count=d.likes,
            dislike_count=d.dislikes,
            implicit=implicit_score(config.beta_s * d.sum_w),
            interaction_count=d.feedbacks,
            shown_count=d.shown,
        )
        for d in dishes
    ]
    ranked = rank_candidates(candidates, UserState(user, m, shown), config.params)
    return {item.dish_id: item.rank for item in ranked}


def _rank_change(
    dishes: list[Dish], user: list[float], m: int, shown: int, index: int, w: int, config: Config
) -> int:
    """Rank of dishes[index] after one more feedback w minus before (RECO-04 in memory; the dish
    was shown once more). Negative = moved up."""
    before = _ranks(dishes, user, m, shown, config)[dishes[index].dish_id]
    dish = dishes[index]
    rated = replace(
        dish,
        likes=dish.likes + (w == 1),
        dislikes=dish.dislikes + (w == -1),
        sum_w=dish.sum_w + w,
        feedbacks=dish.feedbacks + 1,
        shown=dish.shown + 1,
    )
    after_dishes = [*dishes[:index], rated, *dishes[index + 1 :]]
    moved = move_user_vector(user, dish.vector, config.beta_u, w)
    after = _ranks(after_dishes, moved, m + 1, shown + 1, config)[dish.dish_id]
    return after - before


# The live case of 2026-11-29: cosines bunched near 1.0 (one outlier sets the MinMax low end),
# a user with m = 10 who has seen 134 dishes; the list is ranked 1, 2, 3, 4, 5 as written.
USER = [0.5, 0.25, 0.5, 0.0, 0.75, 0.0, 0.0, 0.0, 0.25, 0.5, 0.5, 0.5]
LIVE_LIKE = [
    Dish(1, [0.5, 0.25, 0.5, 0.0, 0.75, 0.0, 0.0, 0.0, 0.5, 0.25, 0.5, 0.5], likes=9),
    Dish(2, [0.25, 0.25, 0.5, 0.0, 0.75, 0.0, 0.0, 0.0, 0.25, 0.75, 0.5, 0.75], likes=7),
    Dish(3, [0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.25], likes=8),
    Dish(4, [0.5, 0.25, 0.75, 0.0, 0.75, 0.25, 0.0, 0.0, 0.25, 0.25, 0.75, 0.5], likes=6),
    Dish(5, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0], likes=2),
]
TOP, FOURTH = 0, 3


def test_version_four_lets_a_first_like_push_the_top_dish_down() -> None:
    # Why version 5 exists: Implicit ≈ 0.515 drags Personalized below the dish's Explicit, and the
    # extra impression lowers its Exploration.
    for config, change in ((VERSION_4, 3), (VERSION_5, 0)):
        assert _rank_change(LIVE_LIKE, USER, 10, 134, TOP, 1, config) == change


def test_version_five_moves_a_first_like_up_and_a_first_dislike_down() -> None:
    assert _rank_change(LIVE_LIKE, USER, 10, 134, FOURTH, 1, VERSION_4) == 0
    assert _rank_change(LIVE_LIKE, USER, 10, 134, FOURTH, 1, VERSION_5) == -1
    assert _rank_change(LIVE_LIKE, USER, 10, 134, 1, -1, VERSION_5) > 0


def _random_case(rng: random.Random) -> tuple[list[Dish], list[float], int, int]:
    """30 dishes on the ontology's discrete scale with random votes and impressions; no earlier
    feedback of this user, so every feedback below is a first one."""
    scale = (0.0, 0.25, 0.5, 0.75, 1.0)
    dishes = []
    for dish_id in range(30):
        vector = [rng.choice(scale) for _ in range(12)]
        vector[dish_id % 12] = max(vector[dish_id % 12], 0.25)  # never the zero vector
        dishes.append(
            Dish(
                dish_id,
                vector,
                likes=rng.randint(0, 9),
                dislikes=rng.randint(0, 4),
                shown=rng.randint(0, 5),
            )
        )
    user = [rng.choice(scale) for _ in range(12)]
    user[4] = max(user[4], 0.25)
    return dishes, user, rng.randint(0, 15), rng.randint(0, 200)


def _wrong_way(config: Config) -> int:
    """First feedbacks that move the dish the wrong way, over a fixed sample of 600."""
    rng = random.Random(7)
    wrong = 0
    for _ in range(100):
        dishes, user, m, shown = _random_case(rng)
        for index in rng.sample(range(len(dishes)), 3):
            wrong += _rank_change(dishes, user, m, shown, index, 1, config) > 0
            wrong += _rank_change(dishes, user, m, shown, index, -1, config) < 0
    return wrong


def test_version_five_almost_never_moves_a_first_feedback_the_wrong_way() -> None:
    # Not a strict guarantee: the user vector moves too, which can lift a similar dish past the
    # liked one. Version 4 gets about one in twenty wrong on the same sample (29 of 600).
    assert _wrong_way(VERSION_5) <= 3
    assert _wrong_way(VERSION_4) >= 20


# ------------------------------------------------------------------ database


def test_migration_adds_version_five_inactive_as_version_four_with_new_coefficients(
    migrated_engine: Engine,
) -> None:
    with migrated_engine.connect() as connection:
        rows = {
            row.config_version: row
            for row in connection.execute(
                text(
                    "SELECT config_version, params, is_active FROM recommendation.algorithm_configs"
                    " WHERE config_version IN (4, 5)"
                )
            )
        }
    changed = {"beta_u": 0.1, "beta_s": 20, "k": 1, "k_prime": 3, "gamma": 0.05}
    assert {**rows[4].params, **changed} == rows[5].params
    expected = VERSION_5.params
    assert (rows[5].params["k"], rows[5].params["k_prime"]) == (expected.k, expected.k_prime)
    assert rows[5].params["gamma"] == expected.gamma


USER_ID = 1_900_801
DISH_A, DISH_B, DISH_C = 1_900_811, 1_900_812, 1_900_813


def _seed(db: Connection) -> None:
    """A likes twice and one dislike (r = 0.03 with β_s = 0.03), B one like, C impressions only."""
    db.execute(
        text("INSERT INTO recommendation.user_preference_vectors (user_id) VALUES (:u)"),
        {"u": USER_ID},
    )
    events = [(DISH_A, 1), (DISH_A, 1), (DISH_A, -1), (DISH_B, 1)]
    for dish_id, w in events:
        db.execute(
            text(
                "INSERT INTO recommendation.interaction_events"
                " (event_uuid, user_id, dish_id, event_type, w, config_version, occurred_at)"
                " VALUES (:e, :u, :d, :t, :w, 4, :at)"
            ),
            {
                "e": uuid.uuid4(),
                "u": USER_ID,
                "d": dish_id,
                "t": "like" if w == 1 else "dislike",
                "w": w,
                "at": datetime.now(UTC),
            },
        )
    for dish_id, raw, count in ((DISH_A, 0.03, 3), (DISH_B, 0.03, 1), (DISH_C, 0.0, 0)):
        db.execute(
            text(
                "INSERT INTO recommendation.user_dish_scores"
                " (user_id, dish_id, implicit_raw, implicit_score, interaction_count, shown_count)"
                " VALUES (:u, :d, :r, :s, :n, 4)"
            ),
            {"u": USER_ID, "d": dish_id, "r": raw, "s": implicit_score(raw), "n": count},
        )


def _scores(db: Connection) -> dict[int, tuple[float, float]]:
    rows = db.execute(
        text(
            "SELECT dish_id, implicit_raw, implicit_score FROM recommendation.user_dish_scores"
            " WHERE user_id = :u"
        ),
        {"u": USER_ID},
    )
    return {row.dish_id: (row.implicit_raw, row.implicit_score) for row in rows}


def test_rebuild_recomputes_implicit_from_the_events_with_the_active_beta_s(db: Connection) -> None:
    _seed(db)

    activate(db, 5)
    result = rebuild_learned_state(db)
    version, beta_s, updated = (
        result.config_version,
        result.learning.beta_s,
        result.implicit_rows,
    )

    assert (version, beta_s) == (5, 20)
    assert updated >= 3
    scores = _scores(db)
    assert scores[DISH_A] == pytest.approx((20.0, implicit_score(20.0)), rel=1e-6)
    assert scores[DISH_B] == pytest.approx((20.0, implicit_score(20.0)), rel=1e-6)
    assert scores[DISH_C] == pytest.approx((0.0, 0.5))

    # Switching back gives the version 4 values again: the rebuild only depends on the events.
    activate(db, 4)
    rebuild_learned_state(db)
    assert _scores(db)[DISH_A] == pytest.approx((0.03, implicit_score(0.03)), rel=1e-5)
