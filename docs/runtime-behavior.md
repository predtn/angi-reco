# Runtime behavior

What the service does in the background and how its write endpoints behave. Algorithm and formulas: [Recommendation_System_Design_Ver1.1.docx](Recommendation_System_Design_Ver1.1.docx).

## Dish vectors

RECO-01 answers at once with the dish `pending`; its vector is generated right after in a background task. A loop started with the app retries `pending` / `failed` dishes every 5 minutes, at most 5 times per content (`attempt_count`), so a dish still `failed` after 5 tries keeps its `last_error` for inspection (Design §2.4).

The backend's outbox worker sends every dish change from then on. Dishes that were already in `core.dishes` before reco first ran can be sent once with the backfill script (rerunning is harmless):

```bash
python scripts/backfill_dishes.py --core-database-url postgresql://angi_backend:backend_dev@localhost:5432/angi --reco-url http://127.0.0.1:8000
```

The script is the only code that reads schema `core`, with the backend role; the service never does.

## Feedback

RECO-04 (`POST /feedback`, sent by the outbox worker for each like / dislike) applies Design §5.2 in one transaction that locks the user's row:

- A known `event_uuid` answers `duplicate` and changes nothing, also when the same event arrives twice at once.
- A dish reco never received is 404 `DISH_NOT_FOUND` (the worker marks the event dead). A dish whose vector is `pending` or `failed` is 503 `DISH_VECTOR_NOT_READY` with `Retry-After: 60`, so the worker retries; the user's later events wait behind it. A deactivated dish that has a vector still counts.
- `occurred_at` needs a time zone: the latest `occurred_at` is the vote counted in `dish_stats`. An older event that arrives late still adds to r, n, the user vector and m.

## Log retention

RECO-05 logs every candidate it ranks in `recommendation_items` (up to 2000 rows per call). A background task (`app/services/log_retention.py`, started with the app, every hour) deletes the rows that were not returned to the user (`is_returned = false`) once their log is older than 2 days, in batches of 5000 per transaction. A row counts as returned when its rank is within the request's `top_k`, so the task only removes the tail beyond `top_k`: with the backend's current `top_k` (DISH-01 and Agent 2000, roadmap AI 1000, roll 200), DISH-01 and Agent requests leave almost nothing to delete. `recommendation_logs` and returned items are kept: they are what the evaluation (Design §6.2: like-rate of top-k, replay) reads.

## Algorithm configuration

Every recommendation uses the one row of `algorithm_configs` with `is_active = true` and logs its `config_version`. Migrations add configurations; they never switch the active one silently.

| `config_version` | Parameters | State |
|---|---|---|
| 1 | Design §3.5, γ = 0 (no exploration) | active |
| 2 | same as 1, γ = 0.1 (UCB, Design §3.4) | added inactive (migration 0003) |
| 3 | same as 1, plus `conversation_m_min = 5`: a conversation request with a vector uses max(m, 5) in Δ ([conversation preferences](Conversation_Preferences_Ver1.0.md)) | added inactive (migration 0005); switch to it to turn the floor on |
| 4 | same as 3, γ = 0.1: the conversation floor and UCB together | added inactive (migration 0006) |
| 5 | same as 4 with β_u = 0.1, β_s = 20, k = 1, k′ = 3, γ = 0.05: a like moves the liked dish up at once (Design §3.5) | added inactive (migration 0007); active on the development database since 2026-11-29 |

A version without `conversation_m_min` behaves as 0 (no floor), so switching to version 2 drops the floor; version 4 has both the floor and UCB.

Why version 5: with β_s = 0.03 and k = 5 one like gives Implicit ≈ 0.515, below the Explicit of most candidates (MinMax cosine, mostly 0.85–1.0), so `(1 − α)·Explicit + α·Implicit` pulled the liked dish down. On the live state of 2026-11-29 (60 users, 3 dishes each), 41% of likes lowered the liked dish's rank with version 4 and none with version 5. In the evaluation simulation (10 seeds × 300 users, paired with version 4) NDCG@10 is +0.004 ± 0.005, NDCG@10 of surveyed users +0.022 ± 0.003, coverage +0.003 ± 0.015 and novelty −0.025 ± 0.007. `tests/test_like_responsive_config.py` keeps the property. What coefficients cannot fix stays open (Design §7): a first dislike still gives a negative user vector, and a dish without votes still has Wilson = 0.

UCB only changes the ranking once the app reports impressions (IMP-01 → RECO-06): until then N_total = 0 and every Exploration score is 0. Switch versions in one transaction, the old one off first (the unique index on `is_active` is checked row by row):

```sql
BEGIN;
UPDATE recommendation.algorithm_configs SET is_active = false WHERE is_active;
UPDATE recommendation.algorithm_configs SET is_active = true WHERE config_version = 3;  -- the version to use
COMMIT;
```

The backend caches a ranked DISH-01 list for 30 minutes, so lists ranked with the previous version can still be paged for that long.

`user_dish_scores` stores Implicit as computed when each feedback arrived (r = Σ β_s·w), so a switch between versions with a different β_s (any switch to or from version 5) must rebuild it from `interaction_events`. `scripts/recompute_implicit.py` switches and rebuilds in one transaction, holding the user row locks that RECO-04 takes; run it while the backend's outbox worker is quiet:

```bash
python -m scripts.recompute_implicit --activate 5 --dry-run   # prints the number of rows
python -m scripts.recompute_implicit --activate 5
```

User vectors are not rebuilt: they keep what earlier versions learned, and new feedback moves them with the new β_u.
