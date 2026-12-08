# Evaluation

Offline evaluation of the recommendation service: the plan of `docs/Recommendation_System_Design_Ver1.1.docx` (version 2.0) §6, run.
The report it produces is `../docs/Recommendation_Evaluation_Report_Ver2.0.docx` (repository root `docs/`, next to the other capstone reports). Ver1.1 (29/11/2026, config 4) stays as submitted.
Nothing here is imported by `app/`. The scripts read schema `recommendation` with the service role and never write to it.

```bash
pip install -e ".[dev,eval]"
python -m evaluation.llm_compare sample          # once: fixes the 80-dish sample and the labelling template
python -m evaluation.llm_compare run --repeats 3 # every provider with a key; skips calls already in results/
python -m evaluation.llm_compare metrics
python -m evaluation.simulate                    # ~10 min; --quick for a smoke run
python -m scripts.rebuild_learned_state --activate 7   # the version live_check takes as active
python -m evaluation.replay                      # after the outbox has delivered the feedback
python -m evaluation.live_check --core-database-url postgresql://angi_backend:backend_dev@localhost:5432/angi
python -m evaluation.report_docx
```

| Script | What it measures |
|---|---|
| `llm_compare.py` | Part 1: dish vectors of OpenAI, Gemini and Claude with the production prompt and schema. It measures failures, latency, tokens and cost, stability over repeats, agreement with the production vectors and with each other, keyword sanity checks, gold labels (when present), and top-10 overlap. |
| `simulate.py` | Part 2: simulated users with a known taste. It covers baselines, the A/B/C ablation, one-at-a-time sweeps of β_u, β_s, k, k′, z, γ and explicit_norm, and the conversation m floor (config 3/4). Design Ver2.0: configs 4–7 with their own formulas (additive mix, virtual votes, user vector from the mean dish, centered cosine), the direction of a first like / dislike, p₀ and the share of user vectors outside [0, 1], and config 7 against 6 in worlds whose true taste is another similarity (centered cosine, Euclidean distance). Before it runs, it checks itself against `app.services.scoring` for configs 1 and 5–7. |
| `replay.py` | It replays the real like/dislike events in time order and reports the AUC of each variant, configs 4–7 included, on the later half. It also shows how much feedback the recommendation logs can be linked to. |
| `live_check.py` | It reads what reco actually learned for the virtual users of `scripts/seed_virtual_users.py` and compares it with their known taste. It checks outbox delivery, whether user vectors order the dishes like the true taste, and the NDCG@10 of each variant ranked by `rank_candidates`, configs 4–7 with their params from `algorithm_configs`, p₀ and the mean dish vector. The tag check (not based on vectors): after 5 likes on dishes of one tag of `core.dish_tags`, the share of that tag in each version's top 20. |
| `report_docx.py`, `findings.py` | They build the test report (.docx, capstone report format) from `results/*.json`. `findings.py` holds the test cases (TC-LLM, TC-SIM, TC-DATA, and TC-V2 for Design Ver2.0): each has a fixed pass criterion, and its status comes from the numbers. A difference is significant only when its 95% interval excludes 0. |

The simulated and the virtual users like dishes by the plain cosine of their hidden taste, the similarity of configs 1–6. A version that changes the similarity (config 7) is therefore scored against by construction; `simulate.py` reports that comparison under three definitions of the true taste, and the tag check does not depend on it.

## Configuration

| Variable | Use |
|---|---|
| `LLM_API_KEY`, `LLM_MODEL` (or `EVAL_OPENAI_API_KEY`, `EVAL_OPENAI_MODEL`) | OpenAI: the service's own settings by default |
| `EVAL_GEMINI_API_KEY`, `EVAL_GEMINI_MODEL` | Gemini, through its OpenAI-compatible endpoint |
| `EVAL_ANTHROPIC_API_KEY` (or `ANTHROPIC_API_KEY`), `EVAL_CLAUDE_MODEL` | Claude, through the Anthropic SDK; model defaults to `claude-opus-5-5` |
| `EVAL_<OPENAI\|GEMINI\|CLAUDE>_PRICE_IN`, `_PRICE_OUT` | USD per 1M tokens. Without them the report shows tokens only, except for the Claude default model, whose published price is built in. |

## Gold labels

Copy `data/gold/_template.csv` to `data/gold/<annotator>.csv` (one file per person) and score the 12 dimensions on the scale 0, 0.25, 0.5, 0.75, 1.
`metrics` uses the dishes that every annotator labelled. It reports agreement between annotators and the MAE and Spearman of each model against the mean label.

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
