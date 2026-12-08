"""config_version 6 (Design Ver2.0 §3.2, §3.3): additive Implicit, Wilson with virtual votes, and a
user vector that starts from the mean dish and stays in [0, 1].

The unit tests need no database; the database tests check the migration row, the rebuild of user
vectors and the community score RECO-05 returns."""

import random
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Connection, Engine, text

from app.main import create_app
from app.services.scoring import (
    COMMUNITY_WILSON_PRIOR,
    MIX_ADDITIVE,
    START_DISH_MEAN,
    Candidate,
    LearningParams,
    Params,
    UserState,
    implicit_score,
    mean_vector,
    move_user_vector,
    overall_like_rate,
    personalized_score,
    rank_candidates,
    wilson_lower_bound,
    wilson_with_prior,
)
from scripts.rebuild_learned_state import activate, rebuild_learned_state

VERSION_6_PARAMS = {
    "beta_u": 0.1,
    "beta_s": 1,
    "k": 1,
    "k_prime": 3,
    "z": 1.96,
    "gamma": 0.05,
    "explicit_norm": "minmax_cosine",
    "ontology_version": 1,
    "conversation_m_min": 5,
    "personalized_mix": "additive",
    "community": "wilson_prior",
    "prior_strength": 4,
    "user_vector_start": "dish_mean",
    "clip_user_vector": True,
}
PARAMS_6 = Params.from_config(VERSION_6_PARAMS)
LEARNING_6 = LearningParams.from_config(VERSION_6_PARAMS)


# ------------------------------------------------------------------ Personalized (§3.2)


@pytest.mark.parametrize("explicit", [0.0, 0.3, 0.6, 0.9, 1.0])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.9])
def test_additive_mix_moves_with_the_feedback_whatever_explicit_is(
    explicit: float, alpha: float
) -> None:
    neutral = personalized_score(explicit, 0.5, alpha, MIX_ADDITIVE)
    liked = personalized_score(explicit, implicit_score(1.0), alpha, MIX_ADDITIVE)
    disliked = personalized_score(explicit, implicit_score(-1.0), alpha, MIX_ADDITIVE)

    assert neutral == pytest.approx(explicit)
    assert disliked <= neutral <= liked
    assert 0.0 <= disliked and liked <= 1.0


def test_convex_mix_is_what_versions_one_to_five_do() -> None:
    # The flaw version 6 removes: a like with Implicit 0.515 lowers a dish whose Explicit is 0.9.
    assert personalized_score(0.9, 0.515, 0.2, "convex") < 0.9
    assert personalized_score(0.9, 0.515, 0.2, MIX_ADDITIVE) > 0.9


# ------------------------------------------------------------------ Community (§3.3)


def test_virtual_votes_tell_a_new_dish_from_a_disliked_one() -> None:
    p0 = overall_like_rate(1753, 700)
    new = wilson_with_prior(0, 0, 1.96, 4, p0)
    disliked = wilson_with_prior(0, 3, 1.96, 4, p0)
    liked_once = wilson_with_prior(1, 0, 1.96, 4, p0)
    loved = wilson_with_prior(9, 0, 1.96, 4, p0)

    # Wilson alone cannot tell "nobody tried it" from "everybody disliked it".
    assert wilson_lower_bound(0, 0, 1.96) == wilson_lower_bound(0, 3, 1.96) == 0
    assert 0 < disliked < new < liked_once < loved
    # Still cautious: a new dish stays well below the overall rate, and 9 likes still count.
    assert new == pytest.approx(wilson_lower_bound(4 * p0, 4 * (1 - p0), 1.96))
    assert new < p0 / 2
    assert loved > 0.6


def test_overall_rate_is_neutral_before_any_vote() -> None:
    assert overall_like_rate(0, 0) == 0.5
    assert overall_like_rate(3, 1) == 0.75


def test_guest_ranking_puts_a_new_dish_above_a_disliked_one() -> None:
    new, disliked, loved = (
        Candidate(1, None, 0, 0),
        Candidate(2, None, 0, 4),
        Candidate(3, None, 6, 0),
    )
    ranked = rank_candidates([disliked, new, loved], None, PARAMS_6, prior_rate=0.7)

    assert [item.dish_id for item in ranked] == [3, 1, 2]
    assert ranked[1].wilson == pytest.approx(wilson_with_prior(0, 0, 1.96, 4, 0.7))


def test_params_of_versions_one_to_five_keep_their_formulas() -> None:
    old = Params.from_config({"k": 5, "k_prime": 5, "z": 1.96, "gamma": 0.1})
    assert (old.personalized_mix, old.community, old.prior_strength) == ("convex", "wilson", 0)
    learning = LearningParams.from_config({"beta_u": 0.03, "beta_s": 0.03})
    assert (learning.user_vector_start, learning.clip_user_vector) == ("zero", False)


# ------------------------------------------------------------------ User vector (§3.2)


def test_a_first_dislike_starts_from_the_mean_dish_and_stays_a_taste() -> None:
    mean = [0.4, 0.1, 0.5, 0.0, 0.6, 0.2, 0.1, 0.0, 0.3, 0.4, 0.5, 0.5]
    spicy = [0.0, 0.0, 0.25, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5]

    old_rule = move_user_vector(None, spicy, 0.1, -1)
    new_rule = move_user_vector(None, spicy, 0.1, -1, start=mean, clip=True)

    assert old_rule is not None and min(old_rule) < 0
    assert new_rule is not None and all(0.0 <= value <= 1.0 for value in new_rule)
    # Less spicy than the average dish, the rest close to the average.
    assert new_rule[5] < mean[5]
    assert new_rule[0] == pytest.approx(mean[0] * 1.1)


def test_clip_keeps_every_dimension_in_the_ontology_range() -> None:
    user = [1.0, 0.0] + [0.5] * 10
    dish = [0.0, 1.0] + [0.5] * 10

    moved = move_user_vector(user, dish, 0.5, -1, clip=True)

    assert moved is not None
    assert moved[0] == 1.0 and moved[1] == 0.0


def test_mean_vector() -> None:
    assert mean_vector([]) is None
    assert mean_vector([[0.0, 1.0], [1.0, 0.0]]) == [0.5, 0.5]


# ------------------------------------------------------------------ Property: first feedback


def _ranks(
    candidates: list[Candidate], user: list[float], m: int, shown: int, params: Params
) -> dict[int, int]:
    # μ of a centered Explicit (version 7): the mean of the sample's dishes.
    center = mean_vector([dish.vector for dish in candidates if dish.vector is not None])
    ranked = rank_candidates(
        candidates, UserState(user, m, shown), params, prior_rate=0.7, center=center
    )
    return {item.dish_id: item.rank for item in ranked}


def wrong_way(seed: int, params: Params = PARAMS_6) -> tuple[int, int]:
    """First likes / dislikes over a fixed random sample that move the dish the wrong way, with the
    learning rules of version 6 (version 7 learns the same way)."""
    rng = random.Random(seed)
    scale = (0.0, 0.25, 0.5, 0.75, 1.0)
    wrong = total = 0
    for _ in range(100):
        dishes = []
        for dish_id in range(30):
            vector = [rng.choice(scale) for _ in range(12)]
            vector[dish_id % 12] = max(vector[dish_id % 12], 0.25)
            dishes.append(
                Candidate(dish_id, vector, rng.randint(0, 9), rng.randint(0, 4), shown_count=3)
            )
        user = [rng.choice(scale) for _ in range(12)]
        user[4] = max(user[4], 0.25)
        # A user with a vector has m ≥ 1: survey answers or feedback made it (a conversation
        # vector is raised to conversation_m_min).
        m, shown = rng.randint(1, 15), rng.randint(30, 200)
        before = _ranks(dishes, user, m, shown, params)
        for index in rng.sample(range(30), 3):
            for w in (1, -1):
                dish = dishes[index]
                rated = Candidate(
                    dish.dish_id,
                    dish.vector,
                    dish.like_count + (w == 1),
                    dish.dislike_count + (w == -1),
                    implicit=implicit_score(LEARNING_6.beta_s * w),
                    interaction_count=1,
                    shown_count=dish.shown_count + 1,
                )
                assert dish.vector is not None
                moved = move_user_vector(user, dish.vector, LEARNING_6.beta_u, w, clip=True)
                assert moved is not None
                after = _ranks(
                    [*dishes[:index], rated, *dishes[index + 1 :]], moved, m + 1, shown, params
                )
                change = after[dish.dish_id] - before[dish.dish_id]
                wrong += change > 0 if w == 1 else change < 0
                total += 1
    return wrong, total


def test_version_six_never_moves_a_first_feedback_the_wrong_way_on_the_sample() -> None:
    wrong, total = wrong_way(7)
    assert total == 600
    assert wrong == 0


# ------------------------------------------------------------------ database


def test_migration_adds_version_six_inactive(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT params, is_active FROM recommendation.algorithm_configs"
                " WHERE config_version = 6"
            )
        ).one()
    assert row.params == VERSION_6_PARAMS
    assert PARAMS_6.community == COMMUNITY_WILSON_PRIOR
    assert LEARNING_6.user_vector_start == START_DISH_MEAN


USER_SURVEYED, USER_NEW = 1_900_901, 1_900_902
DISH_SPICY, DISH_SWEET = 1_900_911, 1_900_912
SPICY = [0.0, 0.0, 0.25, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5]
SWEET = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.25, 0.25, 0.0, 0.25]
SURVEY = [0.5] * 12


def _seed_rebuild(db: Connection) -> None:
    for dish_id, vector in ((DISH_SPICY, SPICY), (DISH_SWEET, SWEET)):
        db.execute(
            text(
                "INSERT INTO recommendation.dish_vectors (dish_id, vec, source_hash, status)"
                " VALUES (:d, CAST(:v AS vector), :h, 'ready')"
            ),
            {"d": dish_id, "v": str(vector), "h": "0" * 64},
        )
    db.execute(
        text(
            "INSERT INTO recommendation.user_preference_vectors (user_id, initial_vec, vec)"
            " VALUES (:u, CAST(:v AS vector), CAST(:v AS vector)), (:n, NULL, NULL)"
        ),
        {"u": USER_SURVEYED, "n": USER_NEW, "v": str(SURVEY)},
    )
    events = [
        (USER_SURVEYED, DISH_SPICY, 1, "2026-12-01T10:00:00+00:00"),
        (USER_SURVEYED, DISH_SWEET, -1, "2026-12-01T11:00:00+00:00"),
        (USER_NEW, DISH_SPICY, -1, "2026-12-01T10:00:00+00:00"),
    ]
    for user_id, dish_id, w, at in events:
        db.execute(
            text(
                "INSERT INTO recommendation.interaction_events"
                " (event_uuid, user_id, dish_id, event_type, w, config_version, occurred_at)"
                " VALUES (gen_random_uuid(), :u, :d, :t, :w, 5, CAST(:at AS timestamptz))"
            ),
            {"u": user_id, "d": dish_id, "t": "like" if w == 1 else "dislike", "w": w, "at": at},
        )


def _vec(db: Connection, user_id: int) -> list[float] | None:
    value = db.execute(
        text("SELECT vec::text FROM recommendation.user_preference_vectors WHERE user_id = :u"),
        {"u": user_id},
    ).scalar_one()
    return None if value is None else [float(part) for part in value.strip("[]").split(",")]


def test_rebuild_replays_user_vectors_with_the_active_rules(db: Connection) -> None:
    _seed_rebuild(db)

    activate(db, 6)
    result = rebuild_learned_state(db)

    assert result.config_version == 6
    expected = move_user_vector(SURVEY, SPICY, 0.1, 1, clip=True)
    expected = move_user_vector(expected, SWEET, 0.1, -1, clip=True)
    assert _vec(db, USER_SURVEYED) == pytest.approx(expected, abs=1e-6)
    new_user = _vec(db, USER_NEW)
    assert new_user is not None and all(0.0 <= value <= 1.0 for value in new_user)

    # Version 5 rules replayed from the same events: the first dislike gives −β_u·Dish again.
    activate(db, 5)
    rebuild_learned_state(db)
    assert _vec(db, USER_NEW) == pytest.approx([-0.1 * value for value in SPICY], abs=1e-6)


NEW_DISH, DISLIKED_DISH, LIKED_DISH = 1_900_921, 1_900_922, 1_900_923


def _set_active(engine: Engine, version: int) -> None:
    with engine.begin() as connection:
        connection.execute(text("UPDATE recommendation.algorithm_configs SET is_active = false"))
        connection.execute(
            text(
                "UPDATE recommendation.algorithm_configs SET is_active = true"
                " WHERE config_version = :v"
            ),
            {"v": version},
        )


@pytest.fixture
def client(migrated_engine: Engine, api_key: str) -> Iterator[TestClient]:
    """A dish without votes and one with 3 dislikes, both without a vector, and a dish with 9 likes
    that is not a candidate: it keeps p₀ above 0 in an empty database (with only dislikes, p₀ = 0
    and every virtual vote is a dislike). Version 6 is active during the test; the version that
    was active before comes back afterwards."""
    with migrated_engine.connect() as connection:
        active = connection.execute(
            text("SELECT config_version FROM recommendation.algorithm_configs WHERE is_active")
        ).scalar_one()

    def cleanup() -> None:
        with migrated_engine.begin() as connection:
            for table in ("dish_stats", "dish_vectors"):
                connection.execute(
                    text(f"DELETE FROM recommendation.{table} WHERE dish_id IN (:a, :b, :c)"),
                    {"a": NEW_DISH, "b": DISLIKED_DISH, "c": LIKED_DISH},
                )

    cleanup()
    with migrated_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO recommendation.dish_vectors (dish_id, source_hash, status) VALUES"
                " (:a, :h, 'pending'), (:b, :h, 'pending'), (:c, :h, 'pending')"
            ),
            {"a": NEW_DISH, "b": DISLIKED_DISH, "c": LIKED_DISH, "h": "0" * 64},
        )
        connection.execute(
            text(
                "INSERT INTO recommendation.dish_stats (dish_id, like_count, dislike_count)"
                " VALUES (:b, 0, 3), (:c, 9, 0)"
            ),
            {"b": DISLIKED_DISH, "c": LIKED_DISH},
        )
    _set_active(migrated_engine, 6)
    try:
        with TestClient(create_app(), headers={"X-Api-Key": api_key}) as test_client:
            yield test_client
    finally:
        _set_active(migrated_engine, active)
        cleanup()


def test_guest_ranking_with_version_six_uses_the_overall_like_rate(
    client: TestClient, migrated_engine: Engine
) -> None:
    payload: dict[str, Any] = {"candidate_dish_ids": [DISLIKED_DISH, NEW_DISH], "context": "list"}
    response = client.post("/recommendations", json=payload)
    assert response.status_code == 200
    body = response.json()

    with migrated_engine.connect() as connection:
        likes, dislikes = connection.execute(
            text(
                "SELECT COALESCE(SUM(like_count), 0), COALESCE(SUM(dislike_count), 0)"
                " FROM recommendation.dish_stats"
            )
        ).one()
    p0 = overall_like_rate(int(likes), int(dislikes))

    assert body["config_version"] == 6
    assert [item["dish_id"] for item in body["items"]] == [NEW_DISH, DISLIKED_DISH]
    new, disliked = body["items"]
    assert new["wilson"] == pytest.approx(wilson_with_prior(0, 0, 1.96, 4, p0))
    assert disliked["wilson"] == pytest.approx(wilson_with_prior(0, 3, 1.96, 4, p0))
