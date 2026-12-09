"""config_version 7 (Design Ver2.0 §3.2): Explicit from the cosine around the mean dish vector μ.

The unit tests need no database; the database tests check the migration row and that RECO-05 logs
the centered cosine with μ read from dish_vectors."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from app.main import create_app
from app.services.scoring import (
    NORM_CENTERED_MINMAX,
    NORM_MINMAX,
    Candidate,
    Params,
    UserState,
    centered_cosine,
    cosine,
    mean_vector,
    rank_candidates,
)
from tests.conftest import set_active_config
from tests.test_config_6 import VERSION_6_PARAMS, wrong_way

VERSION_7_PARAMS = {**VERSION_6_PARAMS, "explicit_norm": NORM_CENTERED_MINMAX}
PARAMS_7 = Params.from_config(VERSION_7_PARAMS)

#             sweet sour salty bitter umami spicy cool astr fatty fresh rich aroma
NOODLE_SOUP = [0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.25, 0.75, 0.25, 1.0]
RICE_PLATE = [0.25, 0.0, 0.75, 0.0, 0.75, 0.0, 0.0, 0.0, 0.75, 0.0, 0.75, 0.5]
SALAD = [0.25, 0.75, 0.25, 0.0, 0.25, 0.25, 0.75, 0.0, 0.0, 1.0, 0.0, 0.5]
DESSERT = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.25, 0.5, 0.5]
DISHES = [NOODLE_SOUP, RICE_PLATE, SALAD, DESSERT]
MEAN = mean_vector(DISHES)
assert MEAN is not None
# A user who liked noodle soups: close to the mean, pulled towards the soup.
USER = [m + 0.3 * (d - m) for m, d in zip(MEAN, NOODLE_SOUP, strict=True)]


def test_params_read_the_explicit_norm() -> None:
    assert PARAMS_7.centered
    assert not Params.from_config(VERSION_6_PARAMS).centered
    old = Params.from_config({"k": 5, "k_prime": 5, "z": 1.96, "gamma": 0.1})
    assert old.explicit_norm == NORM_MINMAX and not old.centered


def test_centering_spreads_the_cosines_the_plain_cosine_crowds() -> None:
    plain = [cosine(USER, dish) for dish in DISHES]
    centered = [centered_cosine(USER, dish, MEAN) for dish in DISHES]

    # Plain cosine: every dish is above 0.6, the rice plate 0.8 next to the soup's 0.95.
    assert all(value is not None and value > 0.6 for value in plain)
    assert plain[1] is not None and plain[1] > 0.8
    # Around μ: the soup is the taste, the rice plate is not, the dessert is the opposite.
    assert centered[0] == pytest.approx(1.0)
    assert centered[1] is not None and centered[1] < 0.5
    assert centered[3] is not None and centered[3] < 0


def test_a_vector_equal_to_the_mean_has_no_centered_cosine() -> None:
    assert centered_cosine(MEAN, NOODLE_SOUP, MEAN) is None
    assert centered_cosine(USER, MEAN, MEAN) is None


def _ranked(params: Params, center: list[float] | None) -> list[int]:
    candidates = [Candidate(index, dish, 0, 0) for index, dish in enumerate(DISHES)]
    ranked = rank_candidates(candidates, UserState(USER, 6, 0), params, 0.5, center)
    return [item.dish_id for item in ranked]


def test_version_seven_ranks_the_liked_kind_first_and_the_opposite_last() -> None:
    assert _ranked(PARAMS_7, MEAN)[0] == 0
    assert _ranked(PARAMS_7, MEAN)[-1] == 3


def test_without_a_mean_the_plain_cosine_is_used() -> None:
    # No ready dish, so no μ: the ranking is version 6's.
    assert _ranked(PARAMS_7, None) == _ranked(Params.from_config(VERSION_6_PARAMS), None)


def test_version_seven_never_moves_a_first_feedback_the_wrong_way_on_the_sample() -> None:
    wrong, total = wrong_way(7, PARAMS_7)
    assert total == 600
    assert wrong == 0


# ------------------------------------------------------------------ database


def test_migration_adds_version_seven_inactive(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT params, is_active FROM recommendation.algorithm_configs"
                " WHERE config_version = 7"
            )
        ).one()
    assert row.params == VERSION_7_PARAMS


USER_ID = 1_900_701
SOUP, RICE, DESSERT_ID = 1_900_711, 1_900_712, 1_900_713


def _cleanup(engine: Engine) -> None:
    with engine.begin() as connection:
        for table in ("recommendation_logs", "user_preference_vectors"):
            connection.execute(
                text(f"DELETE FROM recommendation.{table} WHERE user_id = :u"), {"u": USER_ID}
            )
        connection.execute(
            text("DELETE FROM recommendation.dish_vectors WHERE dish_id BETWEEN :a AND :b"),
            {"a": SOUP, "b": DESSERT_ID},
        )


@pytest.fixture
def client(migrated_engine: Engine, api_key: str) -> Iterator[TestClient]:
    """Three dishes and a user with a vector; version 7 is active during the test and the version
    active before comes back afterwards."""
    with migrated_engine.connect() as connection:
        active = connection.execute(
            text("SELECT config_version FROM recommendation.algorithm_configs WHERE is_active")
        ).scalar_one()
    _cleanup(migrated_engine)
    with migrated_engine.begin() as connection:
        for dish_id, vector in ((SOUP, NOODLE_SOUP), (RICE, RICE_PLATE), (DESSERT_ID, DESSERT)):
            connection.execute(
                text(
                    "INSERT INTO recommendation.dish_vectors (dish_id, vec, source_hash, status)"
                    " VALUES (:d, CAST(:v AS vector), :h, 'ready')"
                ),
                {"d": dish_id, "v": str(vector), "h": "0" * 64},
            )
        connection.execute(
            text(
                "INSERT INTO recommendation.user_preference_vectors"
                " (user_id, vec, survey_answer_count) VALUES (:u, CAST(:v AS vector), 6)"
            ),
            {"u": USER_ID, "v": str(USER)},
        )
        connection.execute(text("UPDATE recommendation.algorithm_configs SET is_active = false"))
        connection.execute(
            text(
                "UPDATE recommendation.algorithm_configs SET is_active = true"
                " WHERE config_version = 7"
            )
        )
    try:
        with TestClient(create_app(), headers={"X-Api-Key": api_key}) as test_client:
            yield test_client
    finally:
        with migrated_engine.begin() as connection:
            connection.execute(
                text("UPDATE recommendation.algorithm_configs SET is_active = false")
            )
            connection.execute(
                text(
                    "UPDATE recommendation.algorithm_configs SET is_active = true"
                    " WHERE config_version = :v"
                ),
                {"v": active},
            )
        _cleanup(migrated_engine)


def test_recommendations_use_the_cosine_around_the_mean_of_active_dishes(
    client: TestClient, migrated_engine: Engine
) -> None:
    response = client.post(
        "/recommendations",
        json={
            "user_id": USER_ID,
            "candidate_dish_ids": [RICE, DESSERT_ID, SOUP],
            "context": "list",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["config_version"] == 7

    with migrated_engine.connect() as connection:
        # μ over every ready active dish, the database's own included.
        mean = connection.execute(
            text(
                "SELECT avg(vec)::text FROM recommendation.dish_vectors"
                " WHERE is_active AND status = 'ready' AND vec IS NOT NULL"
            )
        ).scalar_one()
        logged = dict(
            connection.execute(
                text(
                    "SELECT dish_id, cosine_sim FROM recommendation.recommendation_items"
                    " WHERE request_id = :r"
                ),
                {"r": body["request_id"]},
            ).all()
        )
    center = [float(part) for part in mean.strip("[]").split(",")]
    user = [float(value) for value in str(USER).strip("[]").split(",")]
    for dish_id, vector in ((SOUP, NOODLE_SOUP), (RICE, RICE_PLATE), (DESSERT_ID, DESSERT)):
        assert logged[dish_id] == pytest.approx(centered_cosine(user, vector, center), abs=1e-4)


def test_preferences_give_the_mean_dish_vector_while_version_seven_is_active(
    client: TestClient, migrated_engine: Engine
) -> None:
    """The backend builds conversation vectors around μ (Conversation_Preferences_Ver1.0.md)."""
    body = client.get(f"/users/{USER_ID}/preferences").json()
    with migrated_engine.connect() as connection:
        mean = connection.execute(
            text(
                "SELECT avg(vec)::text FROM recommendation.dish_vectors"
                " WHERE is_active AND status = 'ready' AND vec IS NOT NULL"
            )
        ).scalar_one()
    assert body["center"] == pytest.approx(
        [float(part) for part in mean.strip("[]").split(",")], abs=1e-6
    )
    assert body["vec"] == pytest.approx(USER, abs=1e-6)

    # Plain cosine (version 6): no centre, the backend keeps its current vector.
    set_active_config(migrated_engine, 6)
    assert client.get(f"/users/{USER_ID}/preferences").json()["center"] is None
