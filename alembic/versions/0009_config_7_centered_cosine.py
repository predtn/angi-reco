"""add config_version 7: Explicit from the cosine around the mean dish vector

Every dish vector lies in [0, 1]¹², so the plain cosine between a user and a dish is mostly the
direction both share with the average dish: on the dev data it spans 0.45-0.99 with a median of
0.92, and a broth noodle looks like a broken-rice plate. Version 7 is version 6 with
explicit_norm = centered_minmax_cosine (Recommendation_System_Design Ver2.0 §3.2):

    Explicit = MinMax over the candidates of cosine(User − μ, Dish − μ)

with μ the mean of the ready vectors of active dishes, read at each request (the μ version 6
already starts new users from). The learning rules are those of version 6, so nothing stored
changes; scripts/rebuild_learned_state.py --activate 7 switches it (the rebuild leaves the state
as version 6 left it). Added inactive like 0003-0008 (docs/runtime-behavior.md).

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-08 18:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Copied rather than read from config_version 6 so that this migration keeps producing the same row.
VERSION_7_PARAMS = {
    "beta_u": 0.1,
    "beta_s": 1,
    "k": 1,
    "k_prime": 3,
    "z": 1.96,
    "gamma": 0.05,
    "explicit_norm": "centered_minmax_cosine",
    "ontology_version": 1,
    "conversation_m_min": 5,
    "personalized_mix": "additive",
    "community": "wilson_prior",
    "prior_strength": 4,
    "user_vector_start": "dish_mean",
    "clip_user_vector": True,
}

algorithm_configs = sa.table(
    "algorithm_configs",
    sa.column("config_version", sa.Integer()),
    sa.column("params", postgresql.JSONB()),
    sa.column("is_active", sa.Boolean()),
    sa.column("note", sa.Text()),
    schema="recommendation",
)


def upgrade() -> None:
    op.bulk_insert(
        algorithm_configs,
        [
            {
                "config_version": 7,
                "params": VERSION_7_PARAMS,
                "is_active": False,
                "note": "Version 6 with Explicit = MinMax of cosine(User - mean dish,"
                " Dish - mean dish) (Design Ver2.0 §3.2); not active yet."
                " Switch with scripts/rebuild_learned_state.py --activate 7.",
            }
        ],
    )


def downgrade() -> None:
    # If version 7 was switched on, version 6 takes over again; both learn the same way, so the
    # stored state needs no rebuild. Deleting the row fails while recommendation_logs or
    # interaction_events refer to it.
    op.execute(
        "UPDATE recommendation.algorithm_configs SET is_active = false"
        " WHERE config_version = 7 AND is_active"
    )
    op.execute(
        "UPDATE recommendation.algorithm_configs SET is_active = true WHERE config_version = 6"
        " AND NOT EXISTS (SELECT 1 FROM recommendation.algorithm_configs WHERE is_active)"
    )
    op.execute(algorithm_configs.delete().where(algorithm_configs.c.config_version == 7))
