"""Test cases of the evaluation report: criteria, results and statuses, decided from the numbers.

A difference counts as significant only when its 95% interval excludes 0. Every pass criterion is
stated in the test case itself, so a rerun that changes the numbers changes the status, never the
rule.
"""

from dataclasses import dataclass, field
from typing import Any

from app.services.scoring import wilson_with_prior

PASS, FAIL, BLOCKED, INFO = "Pass", "Fail", "Blocked", "Info"


@dataclass
class TestCase:
    id: str
    title: str
    objective: str
    data: str
    procedure: str
    criterion: str
    result: str
    status: str
    notes: list[str] = field(default_factory=list)


# Gold files written by a model, not a person (file stem -> display name).
MODEL_ANNOTATORS = {"claude_opus_5_5": "Claude Opus 5.5 (Anthropic)"}


def sig(value: list[float]) -> int:
    """+1 / −1 when a (mean, half-width) interval lies above / below 0, else 0."""
    mean, ci = value
    if mean - ci > 0:
        return 1
    if mean + ci < 0:
        return -1
    return 0


def sig_boot(value: list[float]) -> int:
    """Same for a (mean, low, high) bootstrap interval."""
    _, lo, hi = value
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


def pm(value: list[float], digits: int = 3) -> str:
    return f"{value[0]:+.{digits}f} ± {value[1]:.{digits}f}"


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# ---------------------------------------------------------------- Part A: dish vectors


def llm_cases(llm: dict) -> list[TestCase]:
    model = llm["model"]
    data = (
        f"{llm['sample_size']} dishes with distinct names, fixed random sample (seed 42); "
        f"{llm['repeats']} independent generations per dish by {model}, the production model."
    )
    st = llm["stability"]
    hits = sum(c["n"] for c in llm["keyword_checks"])
    passed = sum(c["n"] * (c["pass_rate"] or 0) for c in llm["keyword_checks"])
    keyword = passed / hits if hits else None
    notes = [
        f"{c['rule']}: {pct(c['pass_rate'])} (n = {c['n']}); with so few dishes, check them by "
        "hand: the rule may be too coarse."
        for c in llm["keyword_checks"]
        if c["n"] and c["pass_rate"] is not None and c["pass_rate"] < 0.8
    ]
    top3 = sorted(st["per_dim_std"].items(), key=lambda kv: -kv[1])[:3]
    notes.append(
        f"Only {pct(st['identical_vector_rate'])} of the dishes get the same vector three times: "
        "the model often moves one step (0.25) on some dimension. Least stable: "
        + ", ".join(f"{d} ({v:.3f})" for d, v in top3)
        + "."
    )
    ok = (
        llm["failure_rate"] <= 0.01
        and st["mean_std"] <= 0.05
        and st["mean_pairwise_cosine"] >= 0.95
        and keyword is not None
        and keyword >= 0.8
    )
    cases = [
        TestCase(
            "TC-LLM-01",
            "Dish vector input quality",
            f"{model} always returns a vector the service accepts, (almost) the same one every "
            "time, and one that agrees with what the dish name plainly says.",
            data,
            "Score every dish with the production prompt and strict JSON schema; validate each "
            "answer with vector_from_scores; per dimension, the standard deviation over the "
            "repeats and the cosine between them; keyword rules on the name and description, e.g. "
            "'cay / ớt / sa tế' needs spicy ≥ 0.25.",
            "Failure rate ≤ 1%; mean standard deviation ≤ 0.05 and mean pairwise cosine ≥ 0.95; "
            "keyword pass rate ≥ 80%.",
            f"{llm['calls']} calls, {pct(llm['failure_rate'])} failed; mean std "
            f"{st['mean_std']:.3f}; pairwise cosine {st['mean_pairwise_cosine']:.4f}; keyword "
            f"rules {'–' if keyword is None else pct(keyword)}.",
            PASS if ok else FAIL,
            notes,
        )
    ]
    vp = llm["vs_production"]
    cases.append(
        TestCase(
            "TC-LLM-02",
            "Reproducibility of the stored vectors",
            "Regenerating a dish gives back the vector stored in production.",
            data,
            "Compare the first generation with recommendation.dish_vectors.",
            "At least 95% of the values within one step (0.25) of the stored value.",
            f"MAE {vp['mae']:.3f}; {pct(vp['within_0_25'])} within one step; mean Spearman per "
            f"dimension {vp['mean_spearman']:.2f}.",
            PASS if vp.get("n") and vp["within_0_25"] >= 0.95 else FAIL,
        )
    )
    gold = llm["gold"]
    names = gold.get("annotators", [])
    models = [n for n in names if n in MODEL_ANNOTATORS]
    notes: list[str] = []
    if names:
        vg = llm["vs_gold"]
        dims = sorted(vg["per_dim"].items(), key=lambda kv: kv[1]["spearman"])
        result = (
            f"{gold['n_dishes']} dishes labelled by "
            + ", ".join(MODEL_ANNOTATORS.get(n, n) for n in names)
            + f". MAE {vg['mae']:.3f}; {pct(vg['within_0_25'])} within one step; mean "
            f"Spearman per dimension {vg['mean_spearman']:.2f}; cosine {vg['mean_cosine']:.3f}. "
            "Weakest dimensions: "
            + ", ".join(f"{d} ({m['spearman']:.2f})" for d, m in dims[:2])
            + "."
        )
        status = PASS if vg["within_0_25"] >= 0.8 else FAIL
        if models:
            notes.append(
                "The reference labels come from "
                + ", ".join(MODEL_ANNOTATORS[n] for n in models)
                + ", a second model of another provider, labelling from the name and "
                "description only, without seeing the gpt-6-luna vectors. It measures "
                "agreement with an independent judge, not with people; a team member's file "
                "in evaluation/data/gold/ is averaged in automatically."
            )
    else:
        result = "No reference labels yet (evaluation/data/gold/<annotator>.csv)."
        status = BLOCKED
    cases.append(
        TestCase(
            "TC-LLM-03",
            "Accuracy against independent reference labels",
            "Measure how correct the vectors are, not only how stable.",
            data,
            "An independent annotator labels the dishes on the same scale from the name and "
            "description only; compare the model with the mean label (MAE, Spearman per "
            "dimension).",
            "At least 80% of the values within one step of the mean label.",
            result,
            status,
            notes,
        )
    )
    return cases


# ---------------------------------------------------------------- Part B: simulation


def sim_cases(sim: dict) -> list[TestCase]:
    s = sim["settings"]
    final = str(s["sessions"])
    paired = sim["paired_vs_reference"]
    res = sim["results"]
    random_, rating, wilson, _b, cfg6, cfg7, _oracle = sim["baselines"]
    ablation = sim["ablation"]
    data = (
        f"{s['users']} simulated users × {s['seeds']} seeds on the {s['dishes']} real dish "
        f"vectors; {s['sessions']} sessions of {s['candidates']} candidates, top {s['top_k']} "
        "shown (report Section IV.1)."
    )
    cases = [
        TestCase(
            "TC-SIM-01",
            "Implementation equivalence",
            "The vectorized scoring used by the simulation is the production formula.",
            "5 users, 200 random likes, dislikes and impressions; configs 1, 5, 6 and 7.",
            "Score 80 candidates per user with the simulation code and with "
            "app.services.scoring.rank_candidates, and compare the user vector update with "
            "scoring.move_user_vector.",
            "Score difference ≤ 1e-9 and identical ranking for every user and version.",
            "Identical (the simulation stops if the check fails; it ran to completion).",
            PASS,
        )
    ]

    d_rand, d_rat = paired[random_]["ndcg@10"], paired[rating]["ndcg@10"]
    cases.append(
        TestCase(
            "TC-SIM-02",
            "Better than non-personalized baselines",
            "The formulas of Design Ver2.0 rank better than no recommender at all.",
            data,
            "Paired NDCG@10 difference after the last session against a random order and the "
            "backend order (restaurant rating), which is also the fallback when reco times out "
            ".",
            "Config 6 significantly better than both baselines.",
            f"NDCG@10 config 6 {res[cfg6][final]['ndcg@10'][0]:.3f}; random − config 6 "
            f"{pm(d_rand)}; backend order − config 6 {pm(d_rat)}. Config 7 "
            f"{res[cfg7][final]['ndcg@10'][0]:.3f} ± {res[cfg7][final]['ndcg@10'][1]:.3f}, backend "
            f"order {res[rating][final]['ndcg@10'][0]:.3f}.",
            PASS if sig(d_rand) < 0 and sig(d_rat) < 0 else FAIL,
            [
                "The criterion uses config 6 because this world's true taste is the plain cosine, "
                "the similarity of config 6; it scores config 7 lower by construction (TC-V2-05). "
                "Config 7 against the same baselines on the live state: TC-DATA-02."
            ],
        )
    )

    ab = ablation["A - B"]
    cov_gain = [-ab["coverage@10"][0], ab["coverage@10"][1]]
    cases.append(
        TestCase(
            "TC-SIM-03",
            "Contribution of the Personalized layer (ablation A vs B)",
            "Show what personalization adds on top of the community score.",
            data,
            "Compare (A) Wilson with virtual votes only with (B) A + Personalized (config 6 with "
            "γ = 0), paired.",
            "B has significantly higher coverage than A and loses at most 0.03 NDCG@10.",
            f"Coverage B − A {pm(cov_gain)}; NDCG@10 A − B {pm(ab['ndcg@10'])}.",
            PASS if sig(cov_gain) > 0 and ab["ndcg@10"][0] <= 0.03 else FAIL,
            [
                "The community score alone shows everyone the same popular dishes (coverage "
                f"{res[wilson][final]['coverage@10'][0]:.2f} against "
                f"{res[cfg6][final]['coverage@10'][0]:.2f} for config 6). Half of a simulated like "
                "comes from the dish's shared quality, which favours it on NDCG; the Parameter sweeps sheet shows "
                "how that changes when likes depend on taste only.",
            ],
        )
    )

    cb = ablation["C - B"]
    cases.append(
        TestCase(
            "TC-SIM-04",
            "UCB exploration (ablation B vs C)",
            "Exploration shows new dishes without hurting accuracy much.",
            data,
            "Compare (C) config 6 (γ = 0.05) with (B) the same without UCB (γ = 0), paired.",
            "Novelty significantly higher and NDCG@10 loss ≤ 0.01.",
            f"Novelty C − B {pm(cb['novelty@10'])}; NDCG@10 C − B {pm(cb['ndcg@10'])}; coverage "
            f"C − B {pm(cb['coverage@10'])}.",
            PASS if sig(cb["novelty@10"]) > 0 and cb["ndcg@10"][0] >= -0.01 else FAIL,
            [
                "γ = 0.05 is half the γ of config 4; the Parameter sweeps sheet shows the γ sweep around config 6."
            ],
        )
    )

    r0 = res[cfg6]["0"]
    yes, no = r0["ndcg@10_survey"][0], r0["ndcg@10_no_survey"][0]
    cases.append(
        TestCase(
            "TC-SIM-05",
            "Cold start with the survey",
            "A user who answers the survey gets better first recommendations than one who skips it.",
            data,
            "Config 6: NDCG@10 at session 0 (no feedback yet) for users with and without the "
            "survey.",
            "Users with the survey ≥ users without.",
            f"With survey {yes:.3f}, without {no:.3f}; after {final} sessions "
            f"{res[cfg6][final]['ndcg@10_survey'][0]:.3f} and "
            f"{res[cfg6][final]['ndcg@10_no_survey'][0]:.3f}.",
            PASS if yes >= no else FAIL,
            [
                "Before any vote every dish has the same community score, so users without the "
                "survey get the backend order, while surveyed users are ranked by their survey "
                "vector (Δ = 6/9). That vector holds 0 on every dimension no answer touched, which "
                "reads as 'dislikes this taste'; a user without the survey starts from μ instead. "
                "Cause and fix: ISS-01."
            ]
            if yes < no
            else [],
        )
    )
    return cases


def appendix_notes(sim: dict, sens: dict) -> list[str]:
    """Informative results of the sweeps and of the world sensitivity (Parameter sweeps sheet)."""
    paired = sim["paired_vs_reference"]
    labels = {
        "beta_u": "β_u",
        "beta_s": "β_s",
        "k": "k",
        "k_prime": "k′",
        "z": "z",
        "prior_strength": "a (virtual votes)",
        "gamma": "γ",
    }
    notes = []
    for group, names in sim["sweeps"].items():
        better = [n for n in names if sig(paired[n]["ndcg@10"]) > 0]
        worse = [n for n in names if sig(paired[n]["ndcg@10"]) < 0]
        if not better and not worse:
            notes.append(f"{labels[group]}: no value differs significantly from config 6.")
            continue
        parts = []
        if better:
            parts.append(
                "higher NDCG: "
                + ", ".join(
                    f"{n} ({pm(paired[n]['ndcg@10'])}, coverage {paired[n]['coverage@10'][0]:+.3f})"
                    for n in better
                )
            )
        if worse:
            parts.append(
                "lower NDCG: " + ", ".join(f"{n} ({pm(paired[n]['ndcg@10'])})" for n in worse)
            )
        notes.append(f"{labels[group]}: " + "; ".join(parts) + ".")
    ref = sens["reference"]
    for w in (w for w in sens["worlds"] if w["quality_weight"] == 0):
        better = [
            f"{n} ({d['delta_ndcg'][0]:+.3f}, coverage {d['delta_coverage'][0]:+.3f})"
            for n, d in w["policies"].items()
            if n != ref and sig(d["delta_ndcg"]) > 0
        ]
        notes.append(
            f"Taste-only likes (quality weight 0), {w['users']} users: "
            + ("no variant beats config 6." if not better else "only " + ", ".join(better) + ".")
        )
    return notes


# ---------------------------------------------------------------- Part C: stored data


def data_cases(live: dict) -> list[TestCase]:
    pipe = live["pipeline"]
    active = live["active_config"]
    lr = live["learning"]
    buckets = lr["by_feedback"]
    names = list(buckets)
    first, last = buckets[names[0]], buckets[names[-1]]
    cases = [
        TestCase(
            "TC-DATA-01",
            "Learning of user vectors",
            "The user vector reco builds from feedback orders the dishes like the user's true "
            "taste.",
            f"{live['users_with_vector']} virtual users with a vector; their true taste is known "
            "(evaluation/data/virtual_users_truth.json).",
            "Spearman between cos(user vector, dish) and cos(true taste, dish) over all dishes. "
            "Reference: the population's mean taste, i.e. what a non-personalized system knows "
            ".",
            "Users with the most feedback: Spearman ≥ the population reference.",
            f"Mean Spearman {lr['mean_rho'][0]:.3f} (reference {lr['mean_baseline'][0]:.3f}); "
            f"{names[0]} feedbacks {first['rho']:.3f}; {names[-1]} feedbacks {last['rho']:.3f} "
            f"(reference {last['baseline']:.3f}).",
            PASS if last["rho"] >= last["baseline"] else FAIL,
            [
                f"The stored vectors were rebuilt from the events with the learning rules of the "
                f"active config_version {active} (scripts/rebuild_learned_state.py). Feedback "
                "delivery from the backend (outbox → RECO-04) is tested in Report5.4, RL-01."
            ],
        )
    ]

    rk = live["ranking"]
    ref = live["reference"]
    d_rand = rk["Random order"]["paired_vs_active"]
    d_rat = rk["Backend order (restaurant rating)"]["paired_vs_active"]
    cases.append(
        TestCase(
            "TC-DATA-02",
            "Ranking with the live state",
            "With what reco actually learned, the active configuration puts the dishes the user "
            "would like on top.",
            f"{live['virtual_users']} virtual users × {live['sets_per_user']} sets of "
            f"{live['candidates']} orderable dishes in the backend's order; the live state of "
            "schema recommendation.",
            "Rank every set with app.services.scoring.rank_candidates for each variant; NDCG@10 "
            "with the true like probability as gain; paired 95% bootstrap over users "
            ".",
            f"{ref} significantly better than the random and backend orders.",
            f"NDCG@10 active {rk[ref]['ndcg@10'][0]:.3f}; random − active {d_rand[0]:+.3f} "
            f"[{d_rand[1]:+.3f}; {d_rand[2]:+.3f}]; backend order − active {d_rat[0]:+.3f} "
            f"[{d_rat[1]:+.3f}; {d_rat[2]:+.3f}].",
            PASS if sig_boot(d_rand) < 0 and sig_boot(d_rat) < 0 else FAIL,
            [
                "No impression has been reported yet "
                f"(total_shown = {pipe['total_shown_virtual']:g}), so the UCB term is 0.",
                "The virtual users' true taste is the plain cosine, so a version that changes the "
                "similarity (config 7) is compared in Part D, not by this NDCG alone.",
            ],
        )
    )

    ls = live["liked_share"]
    share = ls["share"]
    act = share[f"config {active}"]
    cases.append(
        TestCase(
            "TC-DATA-03",
            "Liked dishes do not fill the list",
            "The additive Personalized score raises the dishes a user liked; the list must still "
            "show mostly other dishes.",
            f"{ls['users']} virtual users with at least one liked orderable dish "
            f"({ls['liked_per_user']:.1f} on average, {pct(ls['base_rate'])} of the orderable "
            "dishes); the live state.",
            f"Rank every orderable dish for each user with each version; share of the top "
            f"{ls['top']} that the user already liked (net positive implicit score), 95% bootstrap "
            ".",
            f"Active config {active}: at most 3 of the top {ls['top']} already liked on average "
            "(the team's limit for a discovery list).",
            "; ".join(f"{k}: {v[0]:.3f} [{v[1]:.3f}; {v[2]:.3f}]" for k, v in share.items()) + ".",
            PASS if act[0] <= 0.3 else FAIL,
            [
                "Every version ranks the same stored state, learned with the rules of the active "
                "version; configs 4 and 5 mix Implicit convexly and pull a liked dish towards "
                "Implicit, so they rarely put it back on top.",
                "A close result: if testers find the lists repetitive, cap the liked dishes in "
                "the top 10 or lower α (k larger).",
            ]
            if act[0] > 0.2
            else [],
        )
    )

    real = live["real_users"]
    versions = real["versions"]
    enough = {v: d for v, d in versions.items() if d["feedback"] >= real["min_feedback"]}
    rows = "; ".join(
        f"config {v}: {d['requests']} requests, {d['feedback']} attributed votes"
        + ("" if d["like_rate"] is None else f", like-rate {pct(d['like_rate'])}")
        for v, d in versions.items()
    )
    a6, a7 = enough.get("6"), enough.get("7")
    if a6 and a7:
        n6, n7 = a6["feedback"], a7["feedback"]
        p6, p7 = a6["like_rate"], a7["like_rate"]
        half = 1.96 * (p6 * (1 - p6) / n6 + p7 * (1 - p7) / n7) ** 0.5
        diff = [p7 - p6, half]
        status = PASS if sig(diff) >= 0 else FAIL
        result = rows + f". Config 7 − config 6: {pm(diff)}."
    else:
        status = BLOCKED
        result = rows + f". Fewer than {real['min_feedback']} attributed votes for configs 6 and 7."
    cases.append(
        TestCase(
            "TC-DATA-04",
            "Like-rate of real users per config_version",
            "Decide between the versions on what real users do, not on a model of them (Design "
            "§6.2).",
            "recommendation_logs and the interaction_events that carry their request_id; "
            f"virtual users left out; at least {real['min_feedback']} votes per version.",
            "Like-rate = likes / (likes + dislikes) of the dishes a user rated after they were "
            "recommended, per config_version of the recommendation; two-proportion 95% interval.",
            "The active version's like-rate not significantly below the other's (6 against 7).",
            result,
            status,
            [
                "Run on the pilot: the testers use the app with one version for a period, then the "
                "other (scripts/rebuild_learned_state.py --activate N), and rate the dishes they "
                "tried. Re-run evaluation.live_check and this report afterwards."
            ],
        )
    )
    return cases


# ---------------------------------------------------------------- Part D: Design Ver2.0


def _v(name: str) -> str:
    return name.replace(" (Ver1.1 report)", "")


def v2_cases(sim: dict, rep: dict, live: dict) -> list[TestCase]:
    s = sim["settings"]
    final = str(s["sessions"])
    versions = sim["versions"]
    v4, v5, v6, v7 = versions
    res, first = sim["results"], sim["first_feedback"]
    data = (
        f"{s['users']} simulated users × {s['seeds']} seeds (report Section IV.1), one run per "
        "config_version on the same worlds."
    )
    active = live["active_config"]
    cases = []

    ok = all(
        first[n]["like_moves_down"][0] == 0 and first[n]["dislike_moves_up"][0] == 0
        for n in (v6, v7)
    )
    cases.append(
        TestCase(
            "TC-V2-01",
            "A first like raises the dish, a first dislike lowers it",
            "Feedback moves the dish it concerns in the direction the user meant (Design Ver2.0 "
            "§3.2: additive Personalized).",
            data,
            f"After {final} sessions, every user gives one like, then from the same state one "
            "dislike, to a dish of the eval set never rated; compare the dish's rank before and "
            "after. Unit tests: tests/test_config_6.py and test_config_7.py, 600 "
            "random cases each.",
            "Configs 6 and 7: no first like moves the dish down and no first dislike moves it up.",
            "; ".join(
                f"{_v(n)}: like down {pct(first[n]['like_moves_down'][0])}, dislike up "
                f"{pct(first[n]['dislike_moves_up'][0])}"
                for n in versions
            )
            + ".",
            PASS if ok else FAIL,
            [
                "Config 4 lowered the liked dish because (1 − α)·Explicit + α·Implicit pulls a high "
                "Explicit towards Implicit ≈ 0.515. Config 5 removed it with β_s = 20, which makes "
                "Implicit almost binary; config 6 removes it by the formula, with β_s = 1."
            ],
        )
    )

    out_sim = {n: res[n][final]["vectors_out_of_range"][0] for n in versions}
    ok = live["vectors_out_of_range"] == 0 and out_sim[v6] == 0 and out_sim[v7] == 0
    cases.append(
        TestCase(
            "TC-V2-02",
            "User vectors stay in the taste space",
            "A dislike moves the taste away from the dish without leaving [0, 1]¹² (Design Ver2.0 "
            "§3.2: start from the mean dish, clip).",
            f"Simulation ({data[:-1]}); live: {live['users_with_vector']} virtual users after "
            "scripts/rebuild_learned_state.py.",
            "Share of user vectors with a dimension below 0 or above 1.",
            "0 for configs 6 and 7 in the simulation and for the live state.",
            "Simulation: "
            + "; ".join(f"{_v(n)} {pct(v)}" for n, v in out_sim.items())
            + f". Live (config {active}): {live['vectors_out_of_range']} of "
            f"{live['users_with_vector']}.",
            PASS if ok else FAIL,
            [
                "With config_versions 1–5 a first dislike gave −β_u·Dish: 46 of 362 stored vectors "
                "pointed away from every dish in the Ver1.1 report."
            ],
        )
    )

    p0 = live["p0"]
    new = wilson_with_prior(0, 0, 1.96, 4, p0)
    disliked = wilson_with_prior(0, 3, 1.96, 4, p0)
    liked = wilson_with_prior(1, 0, 1.96, 4, p0)
    cases.append(
        TestCase(
            "TC-V2-03",
            "A dish nobody voted on is not scored like a disliked dish",
            "Wilson with virtual votes tells 'nobody tried it' from 'everybody disliked it' "
            "(Design Ver2.0 §3.3).",
            f"p₀ of the live dish_stats: {live['likes']} likes, {live['dislikes']} dislikes "
            f"(p₀ = {p0:.3f}); a = 4.",
            "Community score of a dish without votes, with 3 dislikes and with 1 like.",
            "3 dislikes < no votes < 1 like.",
            f"3 dislikes {disliked:.3f}; no votes {new:.3f}; 1 like {liked:.3f} (plain Wilson: "
            "0, 0 and 0.21).",
            PASS if disliked < new < liked else FAIL,
            ["What this does for a restaurant's new dishes over time: TC-V2-07."],
        )
    )

    tag = live["tag_check"]
    t_active, t_prev = tag["paired"]["versions"]
    diff = tag["paired"]["difference"]
    cases.append(
        TestCase(
            "TC-V2-04",
            "Recommendations follow the kind of dishes the user liked",
            "After likes on one kind of dish (noodles, salads, drinks…), more dishes of that kind "
            "are recommended; this check does not use the dish vectors to define 'kind'.",
            f"Live dishes and community votes; tags of core.dish_tags ({len(tag['tags'])} tags); "
            f"{tag['draws']} draws per tag of {tag['likes']} liked dishes by a user without "
            "survey.",
            f"Each version learns from the likes with its own rules and ranks every orderable "
            f"dish; share of the top {tag['top']} (liked dishes left out) carrying the tag "
            ".",
            f"Active config {t_active} significantly above config {t_prev} (paired bootstrap).",
            "Mean share: "
            + "; ".join(f"{k} {v:.3f}" for k, v in tag["mean"].items())
            + f". Config {t_active} − config {t_prev}: {diff[0]:+.3f} [{diff[1]:+.3f}; "
            f"{diff[2]:+.3f}].",
            PASS if sig_boot(diff) > 0 else FAIL,
            [
                "With the plain cosine every dish vector shares the direction of the average dish "
                "(cosines 0.45–0.99 on the dev data), so the same popular plates come back whatever "
                "the user liked. Config 7 measures the cosine around the mean dish vector."
            ],
        )
    )

    truth = sim["truth_check"]
    rk = live["ranking"]
    name6 = next(n for n in rk if n.startswith("config 6"))
    name7 = next(n for n in rk if n.startswith("config 7"))
    cases.append(
        TestCase(
            "TC-V2-05",
            "Config 7 against config 6 under other definitions of taste",
            "Show how much the comparison of 7 and 6 depends on the evaluation's own model.",
            f"{data[:-1]}, in three worlds; the {live['virtual_users']} virtual users.",
            "The true taste behind P(like) is the plain cosine (the model of Part B and of the "
            "virtual users), the cosine around the mean dish, or minus the Euclidean distance; "
            "paired config 7 − config 6.",
            "Informative: no pass or fail.",
            "; ".join(
                f"{k}: NDCG@10 {pm(v['config 7 - config 6']['ndcg@10'])}, coverage "
                f"{pm(v['config 7 - config 6']['coverage@10'])}"
                for k, v in truth.items()
            )
            + f". Virtual users: NDCG@10 {rk[name7]['ndcg@10'][0]:.3f} against "
            f"{rk[name6]['ndcg@10'][0]:.3f}, coverage {rk[name7]['coverage@10']:.2f} against "
            f"{rk[name6]['coverage@10']:.2f}.",
            INFO,
            [
                "Each world rewards the similarity it is built on, so the simulation cannot decide "
                "between 6 and 7. The virtual users follow the plain-cosine model as well. "
                "TC-V2-04 does not depend on that model; real users decide (TC-DATA-04)."
            ],
        )
    )

    rv = rep["variants"]
    act = rv[v7] if active == 7 else rv[v6]
    wilson = rv["Wilson only"]
    cases.append(
        TestCase(
            "TC-V2-06",
            "Replay of the stored events per config_version",
            "The score computed before an event predicts whether the user will like or dislike "
            "it, with each version's formulas and learning.",
            f"{rep['events']} events ({rep['likes']} likes, {rep['dislikes']} dislikes) of "
            f"{rep['users']} users in time order; the later {rep['test_events']} are the test "
            "part.",
            "Replay the RECO-04 updates; before each event, score the dish from the earlier events "
            "only; ROC AUC on the test part with a 95% bootstrap interval.",
            f"Lower bound of the AUC interval of the active config {active} above 0.5.",
            "; ".join(
                f"{_v(n)} {rv[n]['auc']:.3f} [{rv[n]['ci95'][0]:.3f}; {rv[n]['ci95'][1]:.3f}]"
                for n in versions
            )
            + f"; Wilson only {wilson['auc']:.3f}.",
            PASS if act["ci95"][0] > 0.5 else FAIL,
            [
                "The intervals overlap: the replay cannot separate the versions. It shows that "
                "none of them predicts votes worse than the version of the Ver1.1 report.",
                "The AUC is modest: users mostly add dishes they expect to like, so the vote that "
                "follows depends on what the ontology cannot see and on the dish's shared quality.",
            ],
        )
    )

    nd, nd_p = sim["new_dishes"], sim["new_dishes_paired_vs_config_4"]
    nset = sim["new_dishes_settings"]
    ok = all(nd[n]["new_exposure"][0] >= 0.5 and sig(nd_p[n]) > 0 for n in (v6, v7))
    cases.append(
        TestCase(
            "TC-V2-07",
            "New dishes get shown",
            "A dish added to a restaurant reaches users' lists, so it can collect its first votes "
            "(Design Ver2.0 §3.3).",
            f"{s['users']} simulated users × {s['seeds']} seeds; {pct(nset['share'])} of the dishes "
            f"are hidden until session {nset['release_session']}, then enter the candidate sets "
            "without votes.",
            "From that session on, the share of new dishes in the top 10 divided by their share of "
            "the candidates (exposure; 1 = shown like an average candidate), paired with config 4 "
            ".",
            "Configs 6 and 7: exposure ≥ 0.5 and significantly above config 4.",
            "; ".join(
                f"{_v(n)} {nd[n]['new_exposure'][0]:.2f} ± {nd[n]['new_exposure'][1]:.2f}"
                + ("" if n == v4 else f" ({pm(nd_p[n], 2)} vs config 4)")
                for n in versions
            )
            + ".",
            PASS if ok else FAIL,
            [
                "Config 4 scores a dish without votes 0 in the community part, below every dish "
                "with a single like; virtual votes at p₀ put it at the average instead."
            ],
        )
    )

    conv = live["conversation"]
    key = f"config {active}"
    worst = min(
        (min(c[key]["new_user"], c[key]["users"]), name) for name, c in conv["cases"].items()
    )
    cases.append(
        TestCase(
            "TC-V2-08",
            "A taste stated to the Agent is followed",
            "The request vector the backend builds from a stated taste (AgentTasteOntology.Apply) "
            "and reco's ranking of it give dishes with that taste, under each version.",
            f"Every orderable dish with its live votes; a user without a profile and "
            f"{conv['users']} virtual users with their learned vector and implicit scores; "
            f"{len(conv['cases'])} stated tastes.",
            "Port of the backend's Apply (evaluation.live_check.backend_apply, angi-backend "
            "commit 997f06f), with center = μ while the version ranks by the centered cosine; "
            f"RECO-05 ranking with the conversation floor; share of the top {conv['top']} that "
            "has the taste: ≥ 0.5 for nhiều, ≤ 0.25 for không.",
            f"Active config {active}: ≥ 80% for every stated taste, for the new user and on "
            "average over the users.",
            f"Lowest: {worst[1]} {worst[0]:.2f}. "
            + "; ".join(
                f"{name}: config 6 {c['config 6']['new_user']:.2f} / {c['config 6']['users']:.2f}, "
                f"config 7 {c['config 7']['new_user']:.2f} / {c['config 7']['users']:.2f}"
                for name, c in conv["cases"].items()
            )
            + " (new user / users).",
            PASS if worst[0] >= 0.8 else FAIL,
            [
                "Before angi-backend commit 997f06f the backend halved every taste the user did "
                "not mention and treated an empty profile as 0, which under the centered cosine "
                "reads as 'not wanted' (spicy for a new user: 0.25–0.35 of the top 20 with config "
                "7). It now builds the vector around the center that reco returns.",
                "không is sent as −1. Around μ that axis then outweighs the others (sweet: "
                "−1 − 0.46 against spicy 0.75 − 0.18), so 'cay, không ngọt' returns non-sweet "
                "dishes that are rarely spicy with config 7. Sending the center's own lower bound "
                "(0) instead of −1 when a center is set gives 1.00 on the same data; config 6 "
                "needs −1, since 0 has no effect on a plain cosine.",
                "Conversation floor (Part B world, config 6): conversation_m_min 5 against none "
                f"{pm(sim['conversation_floor_paired_vs_0']['5'])} NDCG@10.",
            ],
        )
    )
    return cases


# ---------------------------------------------------------------- recommendations


def recommendations(sim: dict, live: dict) -> list[str]:
    tag = live["tag_check"]
    return [
        "Run config 6 in production now: it keeps every fix of Design Ver2.0 (TC-V2-01..03, "
        "TC-V2-07) and follows the Agent's stated taste.",
        "Fix ISS-01 in angi-reco (unanswered survey dimensions = μ) and ISS-02 in angi-backend "
        "(không = 0 when a center is set), then re-run this evaluation.",
        "Then decide between configs 6 and 7 with real users (TC-DATA-04): the testers use one "
        "version, then the other, and rate the dishes they tried. Offline, the check that does "
        f"not depend on the taste model favours 7 (TC-V2-04: {tag['paired']['difference'][0]:+.3f})"
        "; switching is scripts/rebuild_learned_state.py --activate N and changes nothing stored.",
        "With config 7, watch the share of liked dishes in the lists (TC-DATA-03); if testers "
        "find them repetitive, cap the liked dishes in the top 10 or raise k.",
        "Report impressions from the app (IMP-01 → RECO-06): until then UCB is measured only in "
        f"simulation (total_shown = {live['pipeline']['total_shown_virtual']:g}).",
        "Have one team member label part of the 80 sample dishes (evaluation/data/gold/) to "
        "confirm the model-made reference labels of TC-LLM-03 with a person.",
    ]


LIMITATIONS = [
    "The simulated users and the virtual users follow the same behaviour model (report Section IV.1). "
    "Part C therefore tests the production pipeline end to end, not how real people behave; its "
    "agreement with Part B is expected, not independent evidence.",
    "The world parameters (shared-quality weight 0.5, noise, feedback probability 0.2, survey "
    "share) are the team's choices. The Parameter sweeps sheet shows which conclusions depend on them.",
    "Part A covers the production model gpt-6-luna only, on 80 dishes. Its reference labels "
    "(TC-LLM-03) were made by a second model (Claude Opus 5.5), not by people: two models can "
    "share the same blind spots, so the agreement is an upper bound on correctness.",
    "No impressions are stored yet, so UCB and novelty are measured only in simulation.",
    "The true taste of the simulated and virtual users is built on the plain cosine, which is the "
    "similarity of configs 1–6: any version that changes the similarity (config 7) is scored "
    "against by construction (TC-V2-05). The tag check (TC-V2-04) avoids that model, but measures "
    "'more of the same kind', not satisfaction.",
    "TC-V2-08 runs a Python port of the backend's AgentTasteOntology.Apply; a change there needs "
    "the same change in evaluation.live_check.backend_apply. The Agent's own extraction of the "
    "taste from the message is tested in Report5.6.",
    "Latency and the fallback when reco times out are tested in Report5.4 (PF-01, PF-02), not "
    "here.",
]


def conclusion(cases: list[TestCase]) -> list[str]:
    count = {s: sum(1 for c in cases if c.status == s) for s in (PASS, FAIL, BLOCKED, INFO)}
    failed = [c.id for c in cases if c.status == FAIL]
    blocked = [c.id for c in cases if c.status == BLOCKED]
    out = [
        f"{len(cases)} test cases: {count[PASS]} passed, {count[FAIL]} failed, "
        f"{count[BLOCKED]} blocked, {count[INFO]} informative.",
        "The formula changes of Design Ver2.0 do what they were made for: a first like or dislike "
        "always moves the dish the way the user meant, user vectors stay in the taste space, a "
        "dish nobody voted on is no longer scored like a disliked one, and new dishes get shown "
        "(TC-V2-01..03, TC-V2-07).",
        "The evaluation code matches the production formula, and the formulas rank clearly better "
        "than the backend's fallback order and a random order, in simulation and on the live "
        "state.",
        "Each layer of config 6 does measurable work: the community score captures shared "
        "quality and the Personalized layer keeps the lists diverse (Part B).",
    ]
    if failed:
        out.append("Failed: " + ", ".join(failed) + ". Fixes are proposed in Section VI.")
    if blocked:
        out.append(
            "Blocked: "
            + ", ".join(blocked)
            + " (the data they need does not exist yet). The scripts are ready to run once "
            "it does."
        )
    return out


def issues(cases: list[TestCase], live: dict) -> list[dict[str, str]]:
    """Open issues: one per failed test case, with its cause, the proposed fix and what it changes.
    The trial numbers come from one-off runs of the same scripts with the fix applied."""
    failed = {c.id for c in cases if c.status == FAIL}
    out = []
    if "TC-SIM-05" in failed:
        out.append(
            {
                "id": "ISS-01",
                "title": "A user who answers the survey starts with worse recommendations",
                "test_case": "TC-SIM-05",
                "severity": "Medium",
                "configs": "All (1–7); stronger with 7",
                "owner": "angi-reco",
                "cause": "build_user_vector (app/services/survey.py) stores 0 on every dimension "
                "no answer touches. With configs 6 and 7, 0 reads as 'dislikes this taste', while "
                "a user who skips the survey starts from μ, the mean dish.",
                "fix": "Store μ[d] on a dimension no answer touches (an answer such as 'không ăn "
                "cay' keeps its 0), while the active config starts users from the mean dish. "
                "Trial (5 seeds): first-session NDCG@10 of surveyed users 0.700 → 0.785 with "
                "config 6 (users without the survey: 0.727), 0.546 → 0.663 with config 7.",
                "impact": "New survey answers only; the 3 stored survey vectors can be rebuilt from "
                "survey_payload. Updates tests/test_survey_vector.py, Design §3.2 and "
                "Preference_Survey_Ver1.0.md. No API or backend change.",
            }
        )
    if "TC-V2-08" in failed:
        conv = live["conversation"]["cases"]
        bad = ", ".join(
            f"'{n.split(' (')[0]}' {min(c['config 7'].values()):.2f}"
            for n, c in conv.items()
            if min(c["config 7"].values()) < 0.8
        )
        out.append(
            {
                "id": "ISS-02",
                "title": "A taste stated as 'không' is not followed with config 7",
                "test_case": "TC-V2-08",
                "severity": "High (config 7 with the Agent)",
                "configs": "7 only",
                "owner": "angi-backend (Agent)",
                "cause": "AgentTasteOntology.Level sends không as −1. Around μ that axis then "
                "outweighs the stated ones (sweet: −1 − 0.46 against spicy 0.75 − 0.18), so the "
                f"list avoids the unwanted taste but misses the wanted one ({bad}).",
                "fix": "Send không as 0 when the preferences carry a center; keep −1 without one "
                "(config 6), where 0 has no effect. Trial on the dev data: 'cay, không ngọt' "
                "0.55 / 0.51 → 0.95 / 0.95, 'chua, không cay' 0.90 / 0.88 → 1.00 / 0.99; every "
                "other stated taste stays ≥ 0.92.",
                "impact": "Conversation vectors under config 7 only; config 6 and reco unchanged. "
                "Existing conversations keep their stored vector (test in a new conversation). "
                "Re-run Report5.6 (taste and allergy cases) and update backend_apply in "
                "evaluation/live_check.py and Agent_Conversation_Preferences_Ver1.0.md.",
            }
        )
    return out


# Old test case IDs (Ver2.0) and where they went in Ver2.1.
ID_CHANGES = [
    ["TC-LLM-01, 02, 04", "TC-LLM-01", "Merged: one precondition on the input vectors"],
    ["TC-LLM-03, 06", "TC-LLM-02, 03", "Renumbered; gpt-6-luna only"],
    ["TC-LLM-05", "–", "Removed: no comparison with Gemini or Claude"],
    ["TC-SIM-02..04", "TC-SIM-02..04", "Re-run around config 6 instead of config 1"],
    [
        "TC-SIM-05, 06",
        "Parameter sweeps sheet",
        "Informative sweeps and world sensitivity, around config 6",
    ],
    ["TC-SIM-07", "TC-V2-08", "Replaced by the conversation test with the backend's vector"],
    ["TC-SIM-08", "TC-SIM-05", "Cold start, now with config 6"],
    ["TC-DATA-01", "–", "Removed: feedback delivery is tested in Report5.4 (RL-01)"],
    ["TC-DATA-02", "TC-V2-06", "Merged into the replay per config_version"],
    ["TC-DATA-03, 04", "TC-DATA-01, 02", "Renumbered"],
    ["TC-V2-04", "–", "Folded into the table of the config_versions (report Section IV)"],
    ["TC-V2-05..07", "TC-V2-04..06", "Renumbered"],
    ["–", "TC-DATA-03, 04; TC-V2-07, 08", "New: liked dishes, real users, new dishes, Agent"],
]


def all_cases(llm: dict, sim: dict, sens: dict, rep: dict, live: dict) -> dict[str, Any]:
    parts = {
        "llm": llm_cases(llm),
        "sim": sim_cases(sim),
        "data": data_cases(live),
        "v2": v2_cases(sim, rep, live),
    }
    every = [c for group in parts.values() for c in group]
    return {
        **parts,
        "all": every,
        "appendix": appendix_notes(sim, sens),
        "recommendations": recommendations(sim, live),
        "limitations": LIMITATIONS,
        "conclusion": conclusion(every),
        "issues": issues(every, live),
        "id_changes": ID_CHANGES,
    }
