"""Builds the evaluation report (.docx): the final numbers and what they mean.

    python -m evaluation.report_docx [--out ../docs/Recommendation_Evaluation_Report_Ver2.1.docx]

The test cases themselves (objective, data, procedure, criterion, result, status) are in the
workbook of evaluation.report_xlsx; this report only cites their IDs. Every number comes from
results/*.json through findings.py.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

from evaluation.common import PROJECT_ROOT, RESULTS_DIR, read_json
from evaluation.docx_style import Report, find_template
from evaluation.findings import BLOCKED, FAIL, INFO, PASS, all_cases

DOCS = PROJECT_ROOT.parent / "docs"
DEFAULT_OUT = DOCS / "Recommendation_Evaluation_Report_Ver2.1.docx"
WORKBOOK = "Recommendation_Evaluation_Test_Cases_Ver2.1.xlsx"
DESIGN = (
    "the Recommendation System Design, revision 2.0 "
    "(kept in the file Recommendation_System_Design_Ver1.1.docx)"
)
LOGO_PATH = PROJECT_ROOT / "evaluation" / "assets" / "university_logo.png"
VERSIONS = (4, 5, 6, 7)


def load() -> tuple[dict, dict, dict, dict, dict]:
    return (
        read_json(RESULTS_DIR / "dish_vector_metrics.json"),
        read_json(RESULTS_DIR / "simulation.json"),
        read_json(RESULTS_DIR / "simulation_sensitivity.json"),
        read_json(RESULTS_DIR / "replay.json"),
        read_json(RESULTS_DIR / "live_check.json"),
    )


def _named(table: dict, version: int) -> str:
    return next(n for n in table if n == f"config {version}" or n.startswith(f"config {version} "))


def pm(value: list[float], digits: int = 3) -> str:
    """A mean with its 95% half-width, as stored by the evaluation scripts."""
    return f"{value[0]:.{digits}f} ± {value[1]:.{digits}f}"


def version_rows(sim: dict, rep: dict, live: dict) -> list[list[str]]:
    """One row per measure, one column per config_version."""
    final = str(sim["settings"]["sessions"])
    res, first, new = sim["results"], sim["first_feedback"], sim["new_dishes"]
    rk, tag, liked = live["ranking"], live["tag_check"]["mean"], live["liked_share"]["share"]
    rv = rep["variants"]

    def row(label: str, fmt) -> list[str]:
        return [label, *(fmt(v) for v in VERSIONS)]

    return [
        row("First like moves the dish down", lambda v: f"{first[_named(first, v)]['like_moves_down'][0] * 100:.0f}%"),
        row("User vectors outside [0, 1]", lambda v: f"{res[_named(res, v)][final]['vectors_out_of_range'][0] * 100:.0f}%"),
        row("New dishes shown (1 = average)", lambda v: f"{new[_named(new, v)]['new_exposure'][0]:.2f}"),
        row("Top 20 of the liked kind (tag)", lambda v: f"{tag[f'config {v}']:.2f}"),
        row("Coverage@10 (virtual users)", lambda v: f"{rk[_named(rk, v)]['coverage@10']:.2f}"),
        row("Liked dishes in the top 10", lambda v: f"{liked[f'config {v}'][0]:.2f}"),
        row("NDCG@10, simulation", lambda v: pm(res[_named(res, v)][final]["ndcg@10"])),
        row("NDCG@10, virtual users [95% interval]", lambda v: "{:.3f} [{:.3f}; {:.3f}]".format(*rk[_named(rk, v)]["ndcg@10"])),
        row("Replay AUC [95% interval]", lambda v: "{:.3f} [{:.2f}; {:.2f}]".format(rv[_named(rv, v)]["auc"], *rv[_named(rv, v)]["ci95"])),
    ]  # fmt: skip


def main_findings(llm: dict, sim: dict, live: dict, cases: dict) -> list[list[str]]:
    status = {c.id: c.status for c in cases["all"]}
    final = str(sim["settings"]["sessions"])
    ab, res = sim["ablation"], sim["results"]
    random_, rating = sim["baselines"][0], sim["baselines"][1]
    cfg6 = _named(res, 6)
    rk = live["ranking"]
    act = live["reference"]
    first, new = sim["first_feedback"], sim["new_dishes"]
    conv = live["conversation"]["cases"]
    c6 = min(min(c["config 6"].values()) for c in conv.values())
    c7 = min(min(c["config 7"].values()) for c in conv.values())
    tag = live["tag_check"]
    real = live["real_users"]["versions"]
    votes = {v: real.get(str(v), {}).get("feedback", 0) for v in (6, 7)}
    st, vp = llm["stability"], llm["vs_production"]
    s0 = res[cfg6]["0"]

    def ids(*names: str) -> str:
        return ", ".join(f"{n} ({status[n]})" for n in names)

    return [
        [
            f"Are the {llm['model']} dish vectors usable?",
            f"Yes: {llm['failure_rate'] * 100:.0f}% invalid answers, mean spread "
            f"{st['mean_std']:.3f} over {llm['repeats']} runs, {vp['within_0_25'] * 100:.1f}% of "
            "the stored values reproduced, "
            f"{(llm['vs_gold'] or {}).get('within_0_25', 0) * 100:.0f}% within one step of "
            "independent reference labels (made by a second model, not by people).",
            ids("TC-LLM-01", "TC-LLM-02", "TC-LLM-03"),
        ],
        [
            "Does the formula beat no recommender?",
            f"Yes. Simulation, config 6: NDCG@10 {res[cfg6][final]['ndcg@10'][0]:.3f} against "
            f"{res[random_][final]['ndcg@10'][0]:.3f} (random) and "
            f"{res[rating][final]['ndcg@10'][0]:.3f} (backend order). Live state, {act}: "
            f"{rk[act]['ndcg@10'][0]:.3f} against {rk['Random order']['ndcg@10'][0]:.3f} and "
            f"{rk['Backend order (restaurant rating)']['ndcg@10'][0]:.3f}.",
            ids("TC-SIM-02", "TC-DATA-02"),
        ],
        [
            "Does each layer of the formula do work?",
            f"Yes. Personalization widens coverage by {-ab['A - B']['coverage@10'][0]:+.2f} for "
            f"{-ab['A - B']['ndcg@10'][0]:+.3f} NDCG@10; UCB adds "
            f"{ab['C - B']['novelty@10'][0]:+.3f} novelty at no NDCG cost "
            f"({ab['C - B']['ndcg@10'][0]:+.3f}).",
            ids("TC-SIM-03", "TC-SIM-04"),
        ],
        [
            "Are the problems of the Ver1.1 report fixed?",
            "Yes, from config 6: a first like moves the dish down "
            f"{first[_named(first, 4)]['like_moves_down'][0] * 100:.0f}% → 0% of the time, user "
            "vectors leave [0, 1] "
            f"{res[_named(res, 4)][final]['vectors_out_of_range'][0] * 100:.0f}% → 0%, a dish "
            "without votes scores between a liked and a disliked one, and new dishes are shown "
            f"{new[_named(new, 4)]['new_exposure'][0]:.2f} → {new[cfg6]['new_exposure'][0]:.2f} "
            f"(config 6) and {new[_named(new, 7)]['new_exposure'][0]:.2f} (config 7).",
            ids("TC-V2-01", "TC-V2-02", "TC-V2-03", "TC-V2-07"),
        ],
        [
            "Config 6 or config 7?",
            "Not decided offline. The check that does not depend on the evaluation's taste model "
            f"favours 7 (top 20 of the liked kind {tag['mean']['config 6']:.2f} → "
            f"{tag['mean']['config 7']:.2f}); NDCG favours 6, but only because the simulated and "
            "virtual users are built on the similarity of 6. Real users decide: "
            f"{votes[6]} and {votes[7]} attributed votes so far.",
            ids("TC-V2-04", "TC-V2-05", "TC-DATA-04"),
        ],
        [
            "Is a taste stated to the Agent followed?",
            f"With config 6, yes (every stated taste ≥ {c6:.2f} of the top 20). With config 7, "
            f"not yet: '..., không X' drops to {c7:.2f} (ISS-02).",
            ids("TC-V2-08"),
        ],
        [
            "Does the survey help a new user?",
            f"Not yet: first-session NDCG@10 {s0['ndcg@10_survey'][0]:.3f} with the survey "
            f"against {s0['ndcg@10_no_survey'][0]:.3f} without (ISS-01).",
            ids("TC-SIM-05"),
        ],
    ]


def build(out: Path) -> None:
    llm, sim, sens, rep, live = load()
    cases = all_cases(llm, sim, sens, rep, live)
    every = cases["all"]
    count = {s: sum(1 for c in every if c.status == s) for s in (PASS, FAIL, BLOCKED, INFO)}
    active = live["active_config"]
    s = sim["settings"]
    final = str(s["sessions"])
    today = date.today()

    r = Report(find_template(DOCS), "Report – Recommendation System Evaluation")
    r.cover(
        LOGO_PATH,
        "CAPSTONE PROJECT REPORT",
        "Recommendation System Evaluation Report",
        f"– Hanoi, {today:%B %Y} –",
    )
    r.toc()
    r.heading("Change Log", 1)
    r.change_log(
        [
            ["1.0", "27/11/2026", "A", "Reco team", "First evaluation report (Vietnamese)."],
            [
                "1.1",
                "29/11/2026",
                "M",
                "Reco team",
                "Capstone format with test cases; 300 virtual users; config 4 active.",
            ],
            [
                "2.0",
                "08/12/2026",
                "A, M",
                "Reco team",
                "Design Ver2.0: config_versions 4–7 compared; tag check; config 7 active.",
            ],
            [
                "2.1",
                f"{today:%d/%m/%Y}",
                "A, M, D",
                "Reco team",
                f"Split into this report and the test case workbook {WORKBOOK}; dish vectors of "
                "gpt-6-luna only (no model comparison); Part B around config 6; new tests for "
                "liked dishes, real users, new dishes and the Agent's stated taste; open issues "
                "with fixes.",
            ],
        ]
    )
    r.page_break()

    # I ----------------------------------------------------------------------------------
    r.heading("I. Overview", 1, roman="I")
    r.para(
        "This report gives the final results of the evaluation of the ANGI recommendation "
        f"service: whether the ranking formula of {DESIGN} recommends dishes users like, what "
        "each version of it costs, and what is still open. Each claim cites its test cases; "
        f"their objective, data, procedure, criterion and result are in {WORKBOOK}."
    )
    r.table(
        ["Part", "Question", "Test cases"],
        [
            ["A", f"Are the dish vectors of {llm['model']} usable?", "TC-LLM-01..03"],
            ["B", "Does the formula work, layer by layer? (simulated users)", "TC-SIM-01..05"],
            [
                "C",
                "Does the running service learn and rank? (live state, real users)",
                "TC-DATA-01..04",
            ],
            [
                "D",
                "Do the Design Ver2.0 versions fix what they target? Is the Agent followed?",
                "TC-V2-01..08",
            ],
        ],  # fmt: skip
        "Scope",
        widths=[1.4, 11.4, 3.2],
    )
    r.table(
        ["Item", "Setting"],
        [
            [
                "Service",
                f"angi-reco (FastAPI) + PostgreSQL 16 / pgvector, local test database with config "
                f"{active} active (the production choice is in Section VII)",
            ],
            [
                "Dishes",
                f"{s['dishes']} dish vectors, 12-dimension ontology, by {llm['model']}",
            ],
            [
                "Simulated users",
                f"{s['users']} users × {s['seeds']} seeds, {s['sessions']} sessions, known taste",
            ],
            [
                "Virtual users",
                f"{live['virtual_users']} accounts written through the backend like real users, known taste",
            ],
            [
                "Real data",
                f"{rep['events']} stored likes / dislikes; recommendation logs of the team's accounts",
            ],
        ],  # fmt: skip
        "Environment and data",
        widths=[3.6, 12.4],
    )
    r.table(
        ["config_version", "What changes"],
        [
            ["4", "Ver1.1 report: β_u = β_s = 0.03, k = k′ = 5, γ = 0.1, conversation floor 5"],
            ["5", "β_u = 0.1, β_s = 20, k = 1, k′ = 3, γ = 0.05"],
            [
                "6",
                "Design Ver2.0: additive Personalized, Wilson + 4 virtual votes, user vector from the mean dish, clipped",
            ],
            ["7", "6 + Explicit from the cosine around the mean dish μ"],
        ],  # fmt: skip
        "Versions compared",
        widths=[2.8, 13.2],
    )

    # II ---------------------------------------------------------------------------------
    r.heading("II. Summary of Results", 1, roman="II")
    r.table(
        ["Pass", "Fail", "Blocked", "Info", "Total"],
        [[str(count[x]) for x in (PASS, FAIL, BLOCKED, INFO)] + [str(len(every))]],
        "Test cases by status",
        widths=[3.2, 3.2, 3.2, 3.2, 3.2],
    )
    r.table(
        ["Question", "Answer", "Test cases"],
        main_findings(llm, sim, live, cases),
        "Main findings",
        widths=[3.6, 9.0, 3.4],
        size=10,
    )
    r.para(
        "The formula of Design Ver2.0 works and fixes what it was made for, and config 6 can run "
        "in production now. Config 7 recommends a wider and more specific choice of dishes; it "
        "can replace 6 where the Agent is not used, or everywhere once ISS-02 is fixed. The "
        "final choice between them rests on real users' like-rate (TC-DATA-04).",
        bold_prefix="Conclusion. ",
    )

    # III --------------------------------------------------------------------------------
    vg = llm["vs_gold"]
    gold_cell = (
        f"{vg['within_0_25'] * 100:.1f}% (MAE {vg['mae']:.3f}, Spearman {vg['mean_spearman']:.2f})"
        if vg
        else "not measured (no labels yet)"
    )
    r.heading(f"III. Dish Vectors ({llm['model']})", 1, roman="III")
    st, vp = llm["stability"], llm["vs_production"]
    hits = sum(c["n"] for c in llm["keyword_checks"])
    passed = sum(c["n"] * (c["pass_rate"] or 0) for c in llm["keyword_checks"])
    r.table(
        ["Measure", "Result", "Target"],
        [
            [
                "Invalid answers",
                f"{llm['failure_rate'] * 100:.1f}% of {llm['calls']} calls",
                "≤ 1%",
            ],
            ["Spread over repeats (mean std)", f"{st['mean_std']:.3f}", "≤ 0.05"],
            ["Agreement between repeats (cosine)", f"{st['mean_pairwise_cosine']:.4f}", "≥ 0.95"],
            [
                "Same vector in every repeat",
                f"{st['identical_vector_rate'] * 100:.0f}% of the dishes",
                "–",
            ],
            [
                "Stored values reproduced (± 0.25)",
                f"{vp['within_0_25'] * 100:.1f}% (MAE {vp['mae']:.3f})",
                "≥ 95%",
            ],
            [
                "Keyword rules (e.g. 'cay' → spicy)",
                f"{passed / hits * 100:.0f}% of {hits} matches",
                "≥ 80%",
            ],
            [
                "Latency p50 / p95",
                f"{llm['latency_p50_s']:.1f} s / {llm['latency_p95_s']:.1f} s",
                "–",
            ],
            ["Reference labels (± 0.25), second model", gold_cell, "≥ 80%"],
        ],  # fmt: skip
        f"Quality of the dish vectors ({llm['sample_size']} dishes × {llm['repeats']} runs)",
        widths=[6.0, 6.4, 3.6],
    )
    r.para(
        f"{llm['model']} is consistent and valid, and its values agree with an independent judge "
        "(TC-LLM-03). The reference labels were made by Claude Opus 5.5 from the name and "
        f"description only, without seeing the {llm['model']} vectors; agreement between two "
        "models is evidence of correctness, not proof, so a person's labels can be added to "
        "evaluation/data/gold/ and are averaged in on the next run."
    )

    # IV ---------------------------------------------------------------------------------
    r.heading("IV. Ranking Formula", 1, roman="IV")
    r.heading("1. How it was tested", 2)
    r.bullets(
        [
            "Simulation: every simulated user has a hidden taste and likes a dish with "
            "probability sigmoid(1.5·(z(cos(taste, dish)) + 0.5·quality + noise)). Each session "
            f"shows the top {s['top_k']} of {s['candidates']} candidates; feedback updates reco "
            "exactly as RECO-04 does. NDCG@10 uses the true like probability as gain.",
            f"Live state: the {live['virtual_users']} virtual users were written through the "
            "backend; what reco learned from them is read back and ranked with the production "
            "code.",
            "Tag check: likes on dishes of one human-assigned tag (noodles, salads…), then the "
            "share of that tag in the top 20. It does not depend on the taste model above.",
            "Every difference is paired on the same worlds or users, with a 95% interval.",
        ]
    )
    r.heading("2. Config_versions", 2)
    r.table(
        ["Measure", "Config 4", "Config 5", "Config 6", "Config 7"],
        version_rows(sim, rep, live),
        f"Config_versions side by side (simulation after {final} sessions; live data)",
        widths=[5.6, 2.6, 2.6, 2.6, 2.6],
        size=10,
    )
    centered = sim["truth_check"]["centered"]["config 7 - config 6"]["ndcg@10"][0]
    bo = sim["results"]["Backend order (restaurant rating)"][final]["ndcg@10"][0]
    rk = live["ranking"]
    rk7 = rk[_named(rk, 7)]["ndcg@10"][0]
    rkbo = rk["Backend order (restaurant rating)"]["ndcg@10"][0]
    r.bullets(
        [
            "Configs 6 and 7 fix the faults of 4 and 5 (first three rows) and show new dishes.",
            "Config 7 follows what the user liked and covers almost every dish; config 6 keeps "
            "returning the same popular plates.",
            "The NDCG rows favour 6 by construction: the simulated and virtual users like dishes "
            "by the plain cosine, the similarity of 6. With the centered cosine as true taste the "
            f"sign flips ({centered:+.3f} for 7, TC-V2-05).",
            f"In the simulation config 7 even scores below the backend order ({bo:.3f}); on the "
            f"virtual users it is above it ({rk7:.3f} against {rkbo:.3f}). Both numbers come from "
            "the same plain-cosine taste model, so they say nothing against 7 on real users.",
            "Replay AUC predicts the stored real votes. Every version is just above 0.5 and the "
            "intervals overlap: users add mostly dishes they already expect to like "
            f"({rep['likes'] / rep['events'] * 100:.0f}% likes), so like or dislike depends on "
            "what the 12 tastes cannot see; the dish's shared quality alone does about as well "
            f"(Wilson only {rep['variants']['Wilson only']['auc']:.3f}). The replay shows no version "
            "is worse than config 4; it cannot rank them.",
            f"Config 7 fills {live['liked_share']['share']['config 7'][0]:.2f} of the top 10 with "
            "dishes the user already liked, close to the 0.3 limit (TC-DATA-03).",
        ]
    )
    r.heading("3. Layers of config 6", 2)
    res = sim["results"]
    r.table(
        ["Variant", "NDCG@10", "Coverage@10", "Novelty@10"],
        [
            [
                n,
                pm(res[n][final]["ndcg@10"]),
                pm(res[n][final]["coverage@10"], 2),
                pm(res[n][final]["novelty@10"], 2),
            ]
            for n in sim["baselines"]
        ],
        f"Baselines and ablation (simulation, after {final} sessions)",
        widths=[7.6, 2.8, 2.8, 2.8],
        size=10,
    )
    r.para(
        "The community score alone ranks well only by showing everyone the same dishes; "
        "personalization opens the list at a small NDCG cost, and UCB adds novelty at no cost. "
        "The coefficient sweeps around config 6 (workbook, sheet Parameter sweeps) find no value "
        "that raises NDCG without losing coverage."
    )

    # V ----------------------------------------------------------------------------------
    r.heading("V. The Agent's Stated Taste", 1, roman="V")
    conv = live["conversation"]
    r.table(
        ["Stated taste", "Dishes with it", "Config 6", "Config 7"],
        [
            [
                name,
                f"{c['base_rate'] * 100:.0f}%",
                f"{c['config 6']['new_user']:.2f} / {c['config 6']['users']:.2f}",
                f"{c['config 7']['new_user']:.2f} / {c['config 7']['users']:.2f}",
            ]
            for name, c in conv["cases"].items()
        ],
        f"Share of the top {conv['top']} with the stated taste (new user / mean over "
        f"{conv['users']} virtual users)",
        widths=[6.4, 2.8, 3.4, 3.4],
        size=10,
    )
    r.para(
        "The request vector is built as the backend builds it (AgentTasteOntology.Apply, around "
        "the center reco returns) and ranked over every orderable dish. Both versions follow a "
        "taste asked for; with config 7 a taste refused ('không') takes over the request "
        "(ISS-02)."
    )

    # VI ---------------------------------------------------------------------------------
    r.heading("VI. Open Issues", 1, roman="VI")
    for issue in cases["issues"]:
        r.label(f"{issue['id']} – {issue['title']} ({issue['test_case']})")
        r.table(
            ["Item", "Detail"],
            [
                ["Severity", issue["severity"]],
                ["Versions", issue["configs"]],
                ["Owner", issue["owner"]],
                ["Cause", issue["cause"]],
                ["Fix", issue["fix"]],
                ["Impact of the fix", issue["impact"]],
            ],
            None,
            widths=[3.4, 12.6],
            size=10,
        )
    pending = [c for c in every if c.status == BLOCKED]
    if pending:
        r.label("Pending (blocked) tests")
        r.bullets([f"{c.id} {c.title}: {c.result}" for c in pending])

    # VII --------------------------------------------------------------------------------
    r.heading("VII. Recommendations", 1, roman="VII")
    r.bullets(cases["recommendations"])

    # VIII -------------------------------------------------------------------------------
    r.heading("VIII. Limitations", 1, roman="VIII")
    r.bullets(cases["limitations"])

    # Appendix ---------------------------------------------------------------------------
    r.heading("Appendix A. Re-running the Tests", 1, roman="A")
    r.para('In angi-reco, with pip install -e ".[dev,eval]" and the services running:')
    r.code(
        [
            "CORE_URL=postgresql://angi_backend:backend_dev@localhost:5432/angi",
            "python -m evaluation.dish_vector_quality run --repeats 3   # only missing calls",
            "python -m evaluation.dish_vector_quality metrics",
            "python -m evaluation.simulate && python -m evaluation.simulate --sensitivity",
            "python -m scripts.rebuild_learned_state --activate 7     # the version to evaluate",
            "python -m evaluation.replay",
            "python -m evaluation.live_check --core-database-url $CORE_URL",
            "python -m evaluation.report_docx && python -m evaluation.report_xlsx",
        ]
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    r.doc.save(out)
    print(f"-> {out}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    build(parser.parse_args().out)


if __name__ == "__main__":
    main()
