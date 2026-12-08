"""add config_version 5: a like moves the liked dish up at once

With versions 1-4 (β_s = 0.03, k = 5) one like gives Implicit ≈ 0.515, below the Explicit of
most candidates (MinMax cosine, mostly 0.85-1.0), so Personalized = (1 − α)·Explicit + α·Implicit
pulled the liked dish down: on the live state 41% of likes lowered the liked dish's rank. Version 5
keeps the formula and changes only coefficients (Design §3.5): β_s = 20 (one like ≈ 0.98, one
dislike ≈ 0.02), k = 1 (α = 0.5 after one feedback), β_u = 0.1 (similar dishes follow faster),
k′ = 3 (keeps coverage with the faster β_u) and γ = 0.05 (less pull towards unseen dishes). The
conversation floor of version 4 stays.

Added inactive like 0003, 0005 and 0006. Switching to it must also recompute the stored Implicit
scores with the new β_s: scripts/rebuild_learned_state.py --activate 5 (named
recompute_implicit.py when this migration was written) does both in one transaction
(docs/runtime-behavior.md, "Algorithm configuration").

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-29 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Copied rather than read from config_version 4 so that this migration keeps producing the same row.
LIKE_RESPONSIVE_PARAMS = {
    "beta_u": 0.1,
    "beta_s": 20,
    "k": 1,
    "k_prime": 3,
    "z": 1.96,
    "gamma": 0.05,
    "explicit_norm": "minmax_cosine",
    "ontology_version": 1,
    "conversation_m_min": 5,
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
                "config_version": 5,
                "params": LIKE_RESPONSIVE_PARAMS,
                "is_active": False,
                "note": "Version 4 with beta_s = 20, k = 1, beta_u = 0.1, k_prime = 3,"
                " gamma = 0.05: a like moves the liked dish up (Design §3.5); not active yet."
                " Switch with scripts/recompute_implicit.py --activate 5.",
            }
        ],
    )


def downgrade() -> None:
    # If version 5 was switched on, version 4 takes over again. Its stored Implicit scores were
    # computed with β_s = 20: run scripts/rebuild_learned_state.py afterwards to rebuild them with
    # 0.03. Deleting the row fails while recommendation_logs or interaction_events refer to it.
    op.execute(
        "UPDATE recommendation.algorithm_configs SET is_active = false"
        " WHERE config_version = 5 AND is_active"
    )
    op.execute(
        "UPDATE recommendation.algorithm_configs SET is_active = true WHERE config_version = 4"
        " AND NOT EXISTS (SELECT 1 FROM recommendation.algorithm_configs WHERE is_active)"
    )
    op.execute(algorithm_configs.delete().where(algorithm_configs.c.config_version == 5))
