"""Recomputes every stored Implicit score with the β_s of the active config_version.

user_dish_scores keeps the raw sum r = Σ β_s·w and Implicit = SoftSign01(r) as computed when each
feedback arrived (Design §3.2), so switching to a version with another β_s changes nothing for past
feedback until r is rebuilt. This script rebuilds it from interaction_events, the full history:
r = β_s · Σ w over the user's events on that dish. Optionally it switches the active version first,
in the same transaction:

    python scripts/recompute_implicit.py --activate 5      # switch to version 5 and recompute
    python scripts/recompute_implicit.py                   # recompute for the active version
    python scripts/recompute_implicit.py --activate 4 --dry-run

Run it while the backend's outbox worker is quiet: a feedback that read the previous version just
before the switch adds its old β_s·w after the rebuild. Running it again gives the same result.
DATABASE_URL is read like the service reads it (environment, then .env).
"""

import argparse
import sys

from sqlalchemy import Connection, create_engine, text

from app.core.config import get_settings

_ACTIVE_BETA_S = """
    SELECT config_version, (params->>'beta_s')::float AS beta_s
    FROM recommendation.algorithm_configs WHERE is_active
"""

# Every row is rebuilt, including those without events (impressions only), whose r is 0.
_REBUILD = """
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


def recompute_implicit(connection: Connection) -> tuple[int, float, int]:
    """(active config_version, its β_s, rows rebuilt). Holds every user row lock, the lock RECO-04
    takes, so no feedback is applied halfway through."""
    row = connection.execute(text(_ACTIVE_BETA_S)).one()
    connection.execute(
        text("SELECT user_id FROM recommendation.user_preference_vectors FOR UPDATE")
    )
    updated = connection.execute(text(_REBUILD), {"beta_s": row.beta_s}).rowcount
    return row.config_version, row.beta_s, updated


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
        version, beta_s, updated = recompute_implicit(connection)
        if args.dry_run:
            transaction.rollback()
        else:
            transaction.commit()
    engine.dispose()
    action = "would rebuild" if args.dry_run else "rebuilt"
    print(f"config_version {version} (beta_s = {beta_s}): {action} {updated} user_dish_scores rows")
    sys.exit(0)


if __name__ == "__main__":
    main()
