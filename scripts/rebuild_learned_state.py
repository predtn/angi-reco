"""Rebuilds what RECO-04 learned from the stored events, with the active config_version's rules.

RECO-04 stores the result of each feedback, not the feedback alone: user_dish_scores keeps
r = Σ β_s·w and Implicit = SoftSign01(r), and user_preference_vectors.vec keeps the user vector
moved by β_u after each like / dislike (Design §3.2). Switching to a version with other learning
rules (β_s, β_u, user_vector_start, clip_user_vector) changes nothing for past feedback until this
state is rebuilt from interaction_events, the full history:

- Implicit: r = β_s · Σ w over the user's events on that dish.
- User vector: start from initial_vec (the survey; NULL when skipped) and replay the user's events
  in time order with move_user_vector. Events on a dish without a vector now are skipped.

Optionally it switches the active version first, in the same transaction:

    python -m scripts.rebuild_learned_state --activate 6      # switch to version 6 and rebuild
    python -m scripts.rebuild_learned_state                   # rebuild for the active version
    python -m scripts.rebuild_learned_state --activate 5 --dry-run

Run it while the backend's outbox worker is quiet: a feedback that read the previous version just
before the switch is applied with the old rules after the rebuild. Running it again gives the same
result. The replay uses today's dish vectors, so a dish whose vector was regenerated since the
event moves the user vector slightly differently than it did then.
DATABASE_URL is read like the service reads it (environment, then .env).
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import Connection, create_engine, text

from app.core.config import get_settings
from app.services.scoring import START_DISH_MEAN, LearningParams, mean_vector, move_user_vector

# Every row is rebuilt, including those without events (impressions only), whose r is 0.
_REBUILD_IMPLICIT = """
    UPDATE recommendation.user_dish_scores AS s
    SET implicit_raw = x.r,
        implicit_score = 0.5 + 0.5 * x.r / (1 + abs(x.r))
    FROM (
        SELECT s2.user_id, s2.dish_id, :beta_s * COALESCE(e.sum_w, 0) AS r
        FROM recommendation.user_dish_scores AS s2
        LEFT JOIN (
            SELECT user_id, dish_id, SUM(w) AS sum_w
            FROM recommendation.interaction_events
            GROUP BY user_id, dish_id
        ) AS e USING (user_id, dish_id)
    ) AS x
    WHERE s.user_id = x.user_id AND s.dish_id = x.dish_id
"""


@dataclass(frozen=True)
class RebuildResult:
    config_version: int
    learning: LearningParams
    implicit_rows: int
    user_vectors: int


def _vector(value: str | None) -> list[float] | None:
    """pgvector's text form '[0.1,0.2,...]'."""
    if value is None:
        return None
    return [float(part) for part in value.strip("[]").split(",")]


def activate(connection: Connection, version: int) -> None:
    """The unique index on is_active is checked row by row: everything off first, then one on."""
    exists = connection.execute(
        text("SELECT 1 FROM recommendation.algorithm_configs WHERE config_version = :v"),
        {"v": version},
    ).scalar()
    if exists is None:
        raise SystemExit(f"config_version {version} does not exist; run the migrations")
    connection.execute(
        text("UPDATE recommendation.algorithm_configs SET is_active = false WHERE is_active")
    )
    connection.execute(
        text(
            "UPDATE recommendation.algorithm_configs SET is_active = true WHERE config_version = :v"
        ),
        {"v": version},
    )


def _rebuild_user_vectors(connection: Connection, learning: LearningParams) -> int:
    dishes = {
        row.dish_id: _vector(row.vec)
        for row in connection.execute(
            text(
                "SELECT dish_id, vec::text AS vec FROM recommendation.dish_vectors"
                " WHERE vec IS NOT NULL"
            )
        )
    }
    start = None
    if learning.user_vector_start == START_DISH_MEAN:
        # The same mean RECO-04 uses: ready vectors of active dishes.
        start = mean_vector(
            [
                vector
                for row in connection.execute(
                    text(
                        "SELECT vec::text AS vec FROM recommendation.dish_vectors"
                        " WHERE vec IS NOT NULL AND is_active AND status = 'ready'"
                    )
                )
                if (vector := _vector(row.vec)) is not None
            ]
        )
    events: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for row in connection.execute(
        text(
            "SELECT user_id, dish_id, w FROM recommendation.interaction_events"
            " ORDER BY occurred_at, id"
        )
    ):
        events[row.user_id].append((row.dish_id, row.w))

    users = connection.execute(
        text(
            "SELECT user_id, initial_vec::text AS initial_vec"
            " FROM recommendation.user_preference_vectors"
        )
    ).all()
    for user in users:
        vector = _vector(user.initial_vec)
        for dish_id, w in events.get(user.user_id, []):
            dish = dishes.get(dish_id)
            if dish is None:
                continue
            vector = move_user_vector(
                vector, dish, learning.beta_u, w, start=start, clip=learning.clip_user_vector
            )
        connection.execute(
            text(
                "UPDATE recommendation.user_preference_vectors"
                " SET vec = CAST(:v AS vector) WHERE user_id = :u"
            ),
            {"u": user.user_id, "v": None if vector is None else str(vector)},
        )
    return len(users)


def rebuild_learned_state(connection: Connection) -> RebuildResult:
    """Rebuilds Implicit and the user vectors for the active version. Holds every user row lock,
    the lock RECO-04 takes, so no feedback is applied halfway through."""
    row = connection.execute(
        text("SELECT config_version, params FROM recommendation.algorithm_configs WHERE is_active")
    ).one()
    learning = LearningParams.from_config(row.params)
    connection.execute(
        text("SELECT user_id FROM recommendation.user_preference_vectors FOR UPDATE")
    )
    implicit_rows = connection.execute(
        text(_REBUILD_IMPLICIT), {"beta_s": learning.beta_s}
    ).rowcount
    user_vectors = _rebuild_user_vectors(connection, learning)
    return RebuildResult(row.config_version, learning, implicit_rows, user_vectors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--activate", type=int, help="config_version to switch to first")
    parser.add_argument("--dry-run", action="store_true", help="roll back instead of committing")
    args = parser.parse_args()

    engine = create_engine(get_settings().sync_database_url)
    with engine.connect() as connection:
        transaction = connection.begin()
        if args.activate is not None:
            activate(connection, args.activate)
        result = rebuild_learned_state(connection)
        if args.dry_run:
            transaction.rollback()
        else:
            transaction.commit()
    engine.dispose()
    action = "would rebuild" if args.dry_run else "rebuilt"
    print(
        f"config_version {result.config_version} ({result.learning}): {action}"
        f" {result.implicit_rows} user_dish_scores rows and {result.user_vectors} user vectors"
    )


if __name__ == "__main__":
    main()
