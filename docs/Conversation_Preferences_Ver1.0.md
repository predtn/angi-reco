# Conversation preferences, version 1

This extension preserves ontology version 1, scoring formulas and cold-start.

- Internal `GET /users/{user_id}/preferences` requires X-Api-Key and returns user_id,
  ontology_version, nullable vec, nullable updated_at and nullable center. Missing rows are
  not inserted.
- `center` is μ, the mean of the ready vectors of active dishes, when the active config_version
  ranks Explicit by the cosine around it (config 7, `explicit_norm = centered_minmax_cosine`), and
  null otherwise. With a centre, reco compares the conversation vector with each dish by
  cosine(vector − μ, dish − μ): a dimension below μ counts as "less than the average dish". A
  vector built for the plain cosine (unstated dimensions halved, an empty profile as 0) then reads
  every unstated taste as unwanted; on the dev data "muốn ăn cay" from an empty profile put 35% spicy
  dishes in the top 20 instead of 100%. With a centre the backend should build the vector around
  it: an empty profile starts from μ and unstated dimensions move towards μ, not towards 0. A null
  centre keeps the plain-cosine rules. The centre is read with the profile, so a conversation keeps
  the one it started with.
- RECO-05 accepts vector_source (profile by default, or conversation) and nullable
  user_vector_override. A conversation requires user_id. Its 12 finite values replace
  only the request vector. Inherited feedback components may be negative or above 1.
  Profile requests cannot override. Zero becomes null; conversation null does not fall
  back to the profile. Responses echo the source and logs snapshot the actual vector.
- Session targets and inheritance are managed by the backend, never persisted to the
  long-term profile. Implicit, Wilson and exploration remain based on existing data.
- Conversation floor on m (config_version 3, `conversation_m_min = 5`): a conversation request
  with a non-null vector ranks with m_eff = max(m, conversation_m_min), so
  Δ = m_eff / (m_eff + k′) is 0.5 for a new user instead of 0 and the stated taste counts
  as much as the pooled Wilson score. Users with m ≥ 5 are unchanged; as real survey answers
  and likes/dislikes raise m past the floor, the floor stops mattering. The floor is never
  stored and never added to m. Profile requests, a null/zero conversation vector and configs
  without the key (versions 1 and 2) keep Δ = m / (m + k′). `recommendation_logs.m` keeps the
  real m; `recommendation_logs.delta` is the Δ actually used.
- RECO-06 accepts an internal positive agent_proposal_id. For conversation-source
  requests it is required; missing references return 409 AGENT_COMMIT_REQUIRED.
  Backend queues all committed dishes in a transactional outbox and sends after commit.
  The public backend impression DTO never forwards a client commit reference.
- First impressions store the proposal reference; repeated (request_id,dish_id) pairs
  do not increment counters again. Impressions never increment m or update implicit.
- Migration 0004 adds recommendation_logs.vector_source/effective_vector and
  recommendation_items.agent_proposal_id (soft reference, no cross-schema FK).
- Apply reco migration and deploy reco before backend. Old callers keep profile behavior;
  backend verifies source support and uses rating fallback if an old reco ignores it.
