"""add config_version 6: additive Implicit, Wilson with virtual votes, a bounded user vector

Version 6 changes formulas (Recommendation_System_Design Ver2.0 §3.2, §3.3); the options below are
read by app.services.scoring with defaults that keep versions 1-5 as they were:

- personalized_mix = additive: Personalized = clip(Explicit + α·(2·Implicit − 1), 0, 1), so a like
  can only raise a dish and a dislike only lower it. Version 5 got close with β_s = 20; with the
  additive mix β_s goes back to 1 (one like: Implicit 0.75, +0.25 at α = 0.5).
- community = wilson_prior, prior_strength = 4: Wilson over the dish's votes plus 4 virtual votes
  at the overall like rate p₀ (likes / votes over every dish, read at each request), so a dish
  nobody voted on is no longer scored like one everybody disliked.
- user_vector_start = dish_mean, clip_user_vector: a user without a vector starts from the mean
  dish vector, and every dimension stays in [0, 1]; a first dislike no longer gives a vector
  pointing away from every dish (TC-DATA-03).

β_u, k′, γ and the conversation floor are those of version 5. Added inactive like 0003-0007; switch
with scripts/rebuild_learned_state.py --activate 6, which also rebuilds Implicit and the user
vectors from interaction_events with the new rules (docs/runtime-behavior.md).

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-08 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Copied rather than read from config_version 5 so that this migration keeps producing the same row.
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
                "config_version": 6,
                "params": VERSION_6_PARAMS,
                "is_active": False,
                "note": "Design Ver2.0: additive Implicit (beta_s = 1), Wilson with 4 virtual votes"
                " at the overall like rate, user vector from the mean dish clipped to [0, 1];"
                " not active yet. Switch with scripts/rebuild_learned_state.py --activate 6.",
            }
        ],
    )


def downgrade() -> None:
    # If version 6 was switched on, version 5 takes over again; run
    # scripts/rebuild_learned_state.py afterwards so Implicit and the user vectors follow its rules.
    # Deleting the row fails while recommendation_logs or interaction_events refer to it.
    op.execute(
        "UPDATE recommendation.algorithm_configs SET is_active = false"
        " WHERE config_version = 6 AND is_active"
    )
    op.execute(
        "UPDATE recommendation.algorithm_configs SET is_active = true WHERE config_version = 5"
        " AND NOT EXISTS (SELECT 1 FROM recommendation.algorithm_configs WHERE is_active)"
    )
    op.execute(algorithm_configs.delete().where(algorithm_configs.c.config_version == 6))
