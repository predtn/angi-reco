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
| 5 | same as 4 with β_u = 0.1, β_s = 20, k = 1, k′ = 3, γ = 0.05: a like moves the liked dish up at once (Design §3.5) | added inactive (migration 0007); active on the development database from 2026-11-29 to 2026-12-08 |
| 6 | Design Ver2.0: same as 5 with β_s = 1 and new formulas, `personalized_mix = additive`, `community = wilson_prior` with `prior_strength = 4`, `user_vector_start = dish_mean`, `clip_user_vector = true` | added inactive (migration 0008); active on the development database on 2026-12-08, before version 7 |
| 7 | same as 6 with `explicit_norm = centered_minmax_cosine`: Explicit from the cosine around the mean dish vector (Design Ver2.0 §3.2) | added inactive (migration 0009); active on the development database since 2026-12-08, for the testers to compare with 6 |

A version without `conversation_m_min` behaves as 0 (no floor), so switching to version 2 drops the floor; version 4 has both the floor and UCB. The formula options of versions 6 and 7 default to what versions 1–5 do (`convex`, `wilson`, `zero`, no clip, `minmax_cosine`), so older versions keep their behaviour.

Why version 5: with β_s = 0.03 and k = 5 one like gives Implicit ≈ 0.515, below the Explicit of most candidates (MinMax cosine, mostly 0.85–1.0), so `(1 − α)·Explicit + α·Implicit` pulled the liked dish down. On the live state of 2026-11-29 (60 users, 3 dishes each), 41% of likes lowered the liked dish's rank with version 4 and none with version 5. In the evaluation simulation (10 seeds × 300 users, paired with version 4) NDCG@10 is +0.004 ± 0.005, NDCG@10 of surveyed users +0.022 ± 0.003, coverage +0.003 ± 0.015 and novelty −0.025 ± 0.007. `tests/test_like_responsive_config.py` keeps the property. What coefficients could not fix (a first dislike gave a negative user vector, a dish without votes had Wilson = 0) is what version 6 changes.

Version 6 (Design Ver2.0 §3.2, §3.3):

- **Personalized** = clip(Explicit + α·(2·Implicit − 1), 0, 1). A like can only raise the dish and a dislike only lower it, whatever its Explicit; version 5 needed β_s = 20 for that, version 6 uses β_s = 1 (one like: Implicit 0.75).
- **Community** = Wilson(likes + a·p₀, dislikes + a·(1 − p₀)) with a = 4 and p₀ = likes / votes over every dish, read from `dish_stats` at each request (0.5 before any vote). A dish without votes starts at about 0.27 instead of 0, above a dish only disliked and below a dish liked once. The API field and the log column keep the name `wilson`: they hold the community score of the version used.
- **User vector**: a user without a vector starts from the mean of the ready vectors of active dishes, and every dimension is clipped to [0, 1], so a first dislike no longer gives a vector pointing away from every dish.

Measured on 2026-12-08, paired with version 5 in the evaluation simulation (10 seeds × 300 users): NDCG@10 +0.024 ± 0.007, NDCG@10 of surveyed users −0.008 ± 0.006, coverage −0.085 ± 0.017, novelty −0.027 ± 0.005, cosine between learned and true taste +0.123 ± 0.021. The community score was a product choice between NDCG and coverage: Bayes (likes + 4·p₀)/(n + 4) kept coverage (−0.030) but cost surveyed users −0.020; plain Wilson gave NDCG +0.030 but coverage −0.165 and left new dishes at 0. On the development state, after the switch no user vector has a dimension outside [0, 1] (46 of 362 had a negative sum before), and a guest's median rank is 399 for dishes with one like, 774 for dishes without votes and 955 for dishes only disliked. `tests/test_config_6.py`: no first like or dislike moved the dish the wrong way on 3,600 random cases.

Version 7 (Design Ver2.0 §3.2) changes only Explicit: MinMax over the candidates of cosine(User − μ, Dish − μ), with μ the mean of the ready vectors of active dishes (the μ new users start from), read with pgvector's `avg` at each request that has a user. Every ontology vector lies in [0, 1]¹², so plain cosines share the direction of the average dish: on the development data they span 0.45–0.99 with a median of 0.92, and a user who liked several chicken phở still had a broken-rice plate in the top 10. Around μ the same user's cosines span −0.88 to +0.87. `cosine_sim` in `recommendation_items` logs the cosine used, so the centered one for version 7. A user or dish vector equal to μ has no centered cosine and gets Explicit 0, like a dish without a vector; without any ready dish the plain cosine is used. Conversation vectors are centered the same way, so the backend must build them around μ: `GET /users/{user_id}/preferences` returns μ as `center` while the active version is centered ([conversation preferences](Conversation_Preferences_Ver1.0.md)). The backend builds them around it since angi-backend 997f06f (`AgentTasteOntology.Apply`). One case still fails with version 7: a taste stated as không ("cay, không ngọt") is sent as −1, which around μ outweighs the stated tastes (Evaluation Report Ver2.1, TC-V2-08); until the backend sends 0 for không when a center is set, keep version 6 active wherever the Agent runs. Learning is that of version 6, so switching between 6 and 7 changes nothing stored.

Measured on 2026-12-08 against version 6:

- Tag check on the development data (not based on vectors): a user without a survey likes 5 dishes carrying one tag (20 draws per tag), then the share of the top 20 (liked dishes excluded) carrying that tag. Version 6 → 7: noodles and phở 0.16 → 0.25, hotpot 0.00 → 0.17, desserts 0.00 → 0.31, salads 0.03 → 0.52, vegetarian 0.00 → 0.21, drinks 0.00 → 0.85, fried 0.22 → 0.44, grilled 0.46 → 0.41. With version 6 the same few popular plates come back whatever the user liked.
- Recommendation_Evaluation_Report_Ver2.1 (Part D, TC-V2-01..08) repeats these checks with `evaluation/`, for every version 4–7, and adds new dishes and the Agent's stated taste.
- Evaluation simulation (10 seeds × 300 users): it cannot decide, because its true taste is itself a similarity. With the plain cosine as true taste (the report's simulation) version 7 loses NDCG@10 −0.121 ± 0.007; with the centered cosine it gains +0.062 ± 0.008; with Euclidean distance it loses −0.094 ± 0.005. Coverage gains +0.18 to +0.33 in all three. Partial centering (μ scaled by 0.5–0.85) only lands between the two.

UCB only changes the ranking once the app reports impressions (IMP-01 → RECO-06): until then N_total = 0 and every Exploration score is 0. Switch versions in one transaction, the old one off first (the unique index on `is_active` is checked row by row):

```sql
BEGIN;
UPDATE recommendation.algorithm_configs SET is_active = false WHERE is_active;
UPDATE recommendation.algorithm_configs SET is_active = true WHERE config_version = 3;  -- the version to use
COMMIT;
```

The backend caches a ranked DISH-01 list for 30 minutes, so lists ranked with the previous version can still be paged for that long.

RECO-04 stores what each feedback did, not only the feedback: `user_dish_scores` keeps r = Σ β_s·w and Implicit, and `user_preference_vectors.vec` the user vector moved by β_u. A switch between versions with other learning rules (β_s, β_u, `user_vector_start`, `clip_user_vector`) must rebuild both from `interaction_events`. `scripts/rebuild_learned_state.py` switches and rebuilds in one transaction, holding the user row locks that RECO-04 takes; run it while the backend's outbox worker is quiet:

```bash
python -m scripts.rebuild_learned_state --activate 6 --dry-run   # prints the number of rows
python -m scripts.rebuild_learned_state --activate 6
python -m scripts.rebuild_learned_state --activate 7   # same learning as 6: nothing to rebuild, only the switch
```

Implicit becomes β_s · Σ w per user and dish. A user vector is replayed from `initial_vec` (the survey, NULL when skipped) through the user's events in time order; events on a dish without a vector are skipped, and today's dish vectors are used, so a dish whose vector was regenerated since moves the vector slightly differently than it did then. Switching back to an older version and running the script again gives that version's state.
