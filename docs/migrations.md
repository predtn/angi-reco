# Migrations


Schema `recommendation` changes only through Alembic (`angi-backend/.agents/commit_guide.md` §4).

```bash
# after changing app/models (pull dev first)
alembic revision --autogenerate --rev-id 0002 -m "add something"
# review the file, then
alembic upgrade head
alembic check            # must print "No new upgrade operations detected."
```

- Number revisions in order (`0002`, `0003`, ...). If two pull requests create the same number, the one merged second regenerates its revision on the new head.
- Autogenerate does not see data, raw SQL or extensions: seed rows and `CREATE EXTENSION` are written by hand (see `0001`).
- `vector` must already exist in schema `public`, because role `angi_reco` cannot create extensions. The backend's init script installs it locally; on the self-hosted server the same init script created it when the Postgres volume was first initialized.

## Conversation preferences (migration 0004)

Conversation taste vectors and commit-only Agent impressions are documented in
[Conversation Preferences v1](Conversation_Preferences_Ver1.0.md).
Deploy reco migration `0004` and this service before the matching backend migration/service.
Existing recommendation requests continue to use the long-term profile by default.

## Conversation floor on m (migration 0005)

Adds `algorithm_configs` version 3 (version 1 plus `conversation_m_min = 5`) inactive, like
`0003`. Switching to it is a separate step ([runtime behavior](runtime-behavior.md#algorithm-configuration)).
No schema change and no backend change: the backend already sends `vector_source=conversation`.

## Conversation floor with UCB (migration 0006)

Adds `algorithm_configs` version 4 (version 3 with `gamma = 0.1`) inactive. Version 2 has UCB but
no floor; version 4 keeps both. Switching is the same separate step as for version 3.

## Like-responsive coefficients (migration 0007)

Adds `algorithm_configs` version 5 (version 4 with `beta_u = 0.1`, `beta_s = 20`, `k = 1`,
`k_prime = 3`, `gamma = 0.05`) inactive. No schema change. Switch with
`scripts/rebuild_learned_state.py --activate 5` (named `recompute_implicit.py` until migration
0008), which also rebuilds the stored Implicit scores with the new β_s
([runtime behavior](runtime-behavior.md#algorithm-configuration)). After a downgrade, run the
script again so the scores use β_s = 0.03.

## Config 6: additive Implicit, Wilson with virtual votes (migration 0008)

Adds `algorithm_configs` version 6 (Design Ver2.0) inactive. No schema change: the new formula
options are keys of `params`, read with defaults that keep versions 1–5 as they were. Switch with
`scripts/rebuild_learned_state.py --activate 6`, which also rebuilds Implicit and the user vectors
from `interaction_events` with the new rules. After a downgrade, run the script again for
version 5.

## Config 7: Explicit from the centered cosine (migration 0009)

Adds `algorithm_configs` version 7 (version 6 with `explicit_norm = centered_minmax_cosine`)
inactive. No schema change. It learns like version 6, so switching between 6 and 7 needs no
rebuild; `scripts/rebuild_learned_state.py --activate 7` switches it
([runtime behavior](runtime-behavior.md#algorithm-configuration)). A downgrade gives the active
flag back to version 6.
