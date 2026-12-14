# Evaluation

Offline evaluation of the recommendation service: the plan of `docs/Recommendation_System_Design_Ver1.1.docx` (version 2.0) §6, run.
It produces two files in the repository root `docs/`, next to the other capstone reports:

- `Recommendation_Evaluation_Report_Ver2.1.docx`: the report to read. Final numbers, main findings, open issues with their fix, recommendations.
- `Recommendation_Evaluation_Test_Cases_Ver2.1.xlsx`: the test cases (objective, data, procedure, criterion, result, status) in the format of Report5.4, with the statistics, the issues, the parameter sweeps and the test case IDs of Ver2.0.

Ver1.1 (29/11/2026, config 4) and Ver2.0 (08/12/2026) stay as they were.
Dish vectors are evaluated for the production model (gpt-6-luna) only; there is no comparison between LLM providers.
Nothing here is imported by `app/`. The scripts read schema `recommendation` with the service role and never write to it.

```bash
pip install -e ".[dev,eval]"
python -m evaluation.dish_vector_quality sample           # once: fixes the 80-dish sample and the labelling template
python -m evaluation.dish_vector_quality run --repeats 3  # skips calls already in results/
python -m evaluation.dish_vector_quality metrics
python -m evaluation.simulate                    # ~15 min; --quick for a smoke run
python -m evaluation.simulate --sensitivity      # world sensitivity (sheet Parameter sweeps)
python -m scripts.rebuild_learned_state --activate 7   # the version live_check takes as active
python -m evaluation.replay                      # after the outbox has delivered the feedback
python -m evaluation.live_check --core-database-url postgresql://angi_backend:backend_dev@localhost:5432/angi
python -m evaluation.report_docx
python -m evaluation.report_xlsx
```

| Script | What it measures |
|---|---|
| `dish_vector_quality.py` | Part A: dish vectors of the production model with the production prompt and schema: invalid answers, latency, tokens (and cost with a price), stability over repeats, agreement with the stored vectors, keyword sanity checks, and agreement with the reference labels in `data/gold/`. |
| `simulate.py` | Part B: simulated users with a known taste. Around config 6: baselines, the A/B/C ablation (community only, + Personalized, + UCB), one-at-a-time sweeps of β_u, β_s, k, k′, z, a and γ, the world sensitivity, and the conversation m floor. Design Ver2.0: configs 4–7 with their own formulas (additive mix, virtual votes, user vector from the mean dish, centered cosine), the direction of a first like / dislike, p₀ and the share of user vectors outside [0, 1], config 7 against 6 in worlds whose true taste is another similarity (centered cosine, Euclidean distance), and new dishes (5% of the dishes enter the candidates only from session 5: how often each version shows them). Before it runs, it checks itself against `app.services.scoring` for configs 1 and 5–7. |
| `replay.py` | It replays the real like/dislike events in time order and reports the AUC of each variant, configs 4–7 included, on the later half. |
| `live_check.py` | It reads what reco actually learned for the virtual users of `scripts/seed_virtual_users.py` and compares it with their known taste: whether user vectors order the dishes like the true taste, and the NDCG@10 of each variant ranked by `rank_candidates`, configs 4–7 with their params from `algorithm_configs`, p₀ and the mean dish vector. The tag check (not based on vectors): after 5 likes on dishes of one tag of `core.dish_tags`, the share of that tag in each version's top 20. The Agent check: stated tastes turned into the request vector by `backend_apply`, a port of the backend's `AgentTasteOntology.Apply` (keep it in step), ranked with the conversation floor; share of the top 20 with that taste. The share of each user's top 10 they already liked, and the like-rate of real users' feedback on recommended dishes per config_version. |
| `findings.py` | The test cases (TC-LLM, TC-SIM, TC-DATA, TC-V2): each has a fixed pass criterion, and its status comes from the numbers. A difference is significant only when its 95% interval excludes 0. Also the open issues (one per failed test case, with cause, fix and impact), the recommendations and the limitations. |
| `report_docx.py`, `report_xlsx.py` | They build the report and the test case workbook from `results/*.json` through `findings.py`. |

The simulated and the virtual users like dishes by the plain cosine of their hidden taste, the similarity of configs 1–6. A version that changes the similarity (config 7) is therefore scored against by construction; `simulate.py` reports that comparison under three definitions of the true taste, and the tag check does not depend on it.

## Configuration

| Variable | Use |
|---|---|
| `LLM_API_KEY`, `LLM_MODEL` (or `EVAL_OPENAI_API_KEY`, `EVAL_OPENAI_MODEL`) | The service's own model settings by default |
| `EVAL_OPENAI_PRICE_IN`, `EVAL_OPENAI_PRICE_OUT` | USD per 1M tokens. Without them the report shows tokens only. |

## Gold labels

Copy `data/gold/_template.csv` to `data/gold/<annotator>.csv` (one file per person) and score the 12 dimensions on the scale 0, 0.25, 0.5, 0.75, 1.
`metrics` uses the dishes that every annotator labelled. It reports agreement between annotators and the MAE and Spearman of the model against the mean label.

`data/gold/claude_opus_5_5.csv` holds reference labels made by Claude Opus 5.5 from the name and description only, without the gpt-6-luna vectors. It is a second model, not a person: `findings.MODEL_ANNOTATORS` marks it, and the report says so. A team member's file is averaged in on the next run.

## Virtual users (test data)

`scripts/seed_virtual_users.py` adds 300 virtual travelers to a local or test database. It writes schema `core` with the backend role, doing what RM-13 and REV-01 do:

- `virtual.userNNN@angi.test` accounts, all with the password `Angi@123456`.
- Roadmaps whose items they like or dislike. The feedback reaches reco through the outbox when the backend runs.
- Restaurant reviews, with the rating statistics recomputed.

Each user has a hidden taste, and the like probability follows the model of `simulate.py`. The hidden values go to `data/virtual_users_truth.json`.

```bash
python scripts/seed_virtual_users.py seed  --core-database-url postgresql://angi_backend:backend_dev@localhost:5432/angi
python scripts/seed_virtual_users.py clean --core-database-url postgresql://angi_backend:backend_dev@localhost:5432/angi
```

`clean` removes the users, their roadmaps, feedback and reviews, and gives the counters back. Reco keeps the events it already received.
