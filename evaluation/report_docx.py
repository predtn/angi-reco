"""Builds the evaluation test report (.docx) from results/*.json, in the capstone report format.

    python -m evaluation.report_docx [--out ../docs/Recommendation_Evaluation_Report_Ver2.0.docx]

Format of the other capstone reports: Times New Roman, cover page, table of contents (Word updates
it when the file opens), change log, Roman-numbered sections, "Table N - i." / "Figure N - i."
captions. Every number and every test status comes from llm_metrics.json, simulation.json,
simulation_sensitivity.json, replay.json and live_check.json (see findings.py).
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Times New Roman"
matplotlib.rcParams["mathtext.fontset"] = "stix"
import matplotlib.pyplot as plt  # noqa: E402
from docx.shared import RGBColor  # noqa: E402

from app.core.ontology import DIMENSIONS  # noqa: E402
from evaluation.common import FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR, read_json  # noqa: E402
from evaluation.docx_style import Report, find_template  # noqa: E402
from evaluation.findings import BLOCKED, FAIL, INFO, LABEL, PASS, all_cases  # noqa: E402

# Ver1.1 (config 4) was submitted on 29/11/2026 and is kept as it is.
DEFAULT_OUT = PROJECT_ROOT.parent / "docs" / "Recommendation_Evaluation_Report_Ver2.0.docx"
# Design document: version 2.0 since 08/12/2026, still under its Ver1.1 file name.
DESIGN = "Recommendation_System_Design Ver2.0 (file Recommendation_System_Design_Ver1.1.docx)"
CONFIG_ROWS = {
    1: ["β_u = β_s = 0.03; k = k′ = 5; z = 1.96; γ = 0; MinMax cosine", "No exploration"],
    2: ["as 1, γ = 0.1", "UCB exploration"],
    3: ["as 1, conversation_m_min = 5", "m floor for Agent conversation vectors"],
    4: ["as 3, γ = 0.1", "Floor and UCB (Ver1.1 report)"],
    5: ["as 4, β_u = 0.1, β_s = 20, k = 1, k′ = 3, γ = 0.05", "A like moves the dish up"],
    6: [
        "as 5, β_s = 1; additive Personalized; Wilson + 4 virtual votes at p₀; user vector from "
        "the mean dish, clipped to [0, 1]",
        "Design Ver2.0 formulas",
    ],
    7: ["as 6, Explicit from the cosine around the mean dish vector", "Centered cosine"],
}
LOGO_PATH = PROJECT_ROOT / "evaluation" / "assets" / "university_logo.png"
FONT = "Times New Roman"
RED = RGBColor(0xC0, 0x00, 0x00)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
STATUS_FILL = {PASS: "D9EAD3", FAIL: "F4CCCC", BLOCKED: "FFF2CC", INFO: "DCE9F8"}
HEADER_FILL = "D9D9D9"


# ---------------------------------------------------------------- charts


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_curves(sim: dict, path: Path) -> None:
    names = sim["baselines"]
    cps = sim["settings"]["checkpoints"]
    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=200)
    for i, name in enumerate(names):
        means = [sim["results"][name][str(c)]["ndcg@10"][0] for c in cps]
        cis = [sim["results"][name][str(c)]["ndcg@10"][1] for c in cps]
        ax.plot(cps, means, color=SERIES[i], linewidth=2, marker="o", markersize=4, label=name)
        ax.fill_between(
            cps,
            [m - c for m, c in zip(means, cis, strict=True)],
            [m + c for m, c in zip(means, cis, strict=True)],
            color=SERIES[i],
            alpha=0.12,
            linewidth=0,
        )
    _style(ax)
    ax.set_xlabel("Sessions used (≈ 2 likes / dislikes per session)", color=INK_2, fontsize=8)
    ax.set_ylabel("NDCG@10", color=INK_2, fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_sweeps(sim: dict, path: Path) -> None:
    groups = list(sim["sweeps"].items())
    fig, axes = plt.subplots(1, len(groups), figsize=(7.2, 2.9), dpi=200, sharey=True)
    short = {
        "MinMax_Cosine (current)": "MinMax",
        "Shift (cos + 1) / 2": "Shift",
        "Raw cosine": "Raw",
    }
    for ax, (group, names) in zip(axes, groups, strict=True):
        means = [sim["paired_vs_config_1"][n]["ndcg@10"][0] for n in names]
        cis = [sim["paired_vs_config_1"][n]["ndcg@10"][1] for n in names]
        labels = [short.get(n, n.split("=")[-1].strip()) for n in names]
        ax.bar(
            range(len(names)),
            means,
            yerr=cis,
            color=SERIES[0],
            width=0.6,
            error_kw={"ecolor": INK_2, "elinewidth": 0.8, "capsize": 2},
        )
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xticks(range(len(names)), labels, rotation=90, fontsize=6.5)
        ax.set_title(group, fontsize=8, color=INK)
        _style(ax)
    axes[0].set_ylabel("ΔNDCG@10 vs config 1", color=INK_2, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_gamma(sim: dict, path: Path) -> None:
    names = sim["sweeps"]["gamma"]
    final = str(sim["settings"]["sessions"])
    gammas = [float(n.split("=")[1]) for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), dpi=200)
    for ax, metric, label, color in (
        (axes[0], "ndcg@10", "NDCG@10", SERIES[0]),
        (axes[1], "novelty@10", "Novelty@10 (dishes never shown before)", SERIES[1]),
    ):
        means = [sim["results"][n][final][metric][0] for n in names]
        cis = [sim["results"][n][final][metric][1] for n in names]
        ax.errorbar(
            gammas, means, yerr=cis, color=color, linewidth=2, marker="o", markersize=4, capsize=2
        )
        ax.set_xlabel("γ", color=INK_2, fontsize=8)
        ax.set_title(label, fontsize=8, color=INK)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_stability(llm: dict, path: Path) -> None:
    keys = list(llm["providers"])
    fig, ax = plt.subplots(figsize=(6.6, 2.8), dpi=200)
    width = 0.8 / max(len(keys), 1)
    for i, key in enumerate(keys):
        std = llm["providers"][key]["stability"]["per_dim_std"]
        xs = [j + i * width - 0.4 + width / 2 for j in range(len(DIMENSIONS))]
        ax.bar(
            xs,
            [std.get(d, 0) for d in DIMENSIONS],
            width=width * 0.9,
            color=SERIES[i],
            label=f"{LABEL.get(key, key)} ({llm['providers'][key]['model']})",
        )
    ax.set_xticks(range(len(DIMENSIONS)), DIMENSIONS, rotation=40, fontsize=7)
    ax.set_ylabel("Std over 3 generations", color=INK_2, fontsize=7)
    _style(ax)
    if len(keys) > 1:
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_learning(live: dict, path: Path) -> None:
    buckets = live["learning"]["by_feedback"]
    names = list(buckets)
    fig, ax = plt.subplots(figsize=(6.0, 2.8), dpi=200)
    ax.plot(
        names,
        [buckets[n]["rho"] for n in names],
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=5,
        label="Learned user vector",
    )
    ax.plot(
        names,
        [buckets[n]["baseline"] for n in names],
        color=SERIES[1],
        linewidth=2,
        marker="o",
        markersize=5,
        linestyle="--",
        label="Population mean taste (reference)",
    )
    ax.set_xlabel("Feedback events received per user", color=INK_2, fontsize=8)
    ax.set_ylabel("Spearman with true taste", color=INK_2, fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- content


def build(out: Path) -> None:
    llm = read_json(RESULTS_DIR / "llm_metrics.json")
    sim = read_json(RESULTS_DIR / "simulation.json")
    sens = read_json(RESULTS_DIR / "simulation_sensitivity.json")
    rep = read_json(RESULTS_DIR / "replay.json")
    live = read_json(RESULTS_DIR / "live_check.json")
    cases = all_cases(llm, sim, sens, rep, live)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figs = {
        n: FIGURES_DIR / f"{n}.png" for n in ("curves", "sweeps", "gamma", "stability", "learning")
    }
    chart_curves(sim, figs["curves"])
    chart_sweeps(sim, figs["sweeps"])
    chart_gamma(sim, figs["gamma"])
    chart_stability(llm, figs["stability"])
    chart_learning(live, figs["learning"])

    docs = PROJECT_ROOT.parent / "docs"
    r = Report(find_template(docs), "Report – Recommendation System Evaluation")
    today = date.today()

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
            [
                "1.0",
                "27/11/2026",
                "A",
                "Reco team",
                "First evaluation report (Vietnamese): LLM comparison (OpenAI only), simulation, replay "
                "of 300 development events.",
            ],
            [
                "1.1",
                "29/11/2026",
                "M",
                "Reco team",
                "Capstone report format with test cases, in English; 300 virtual users (2,148 likes / "
                "dislikes, 1,236 reviews); tests on the live reco state (TC-DATA-01..04); config 4 "
                "active.",
            ],
            [
                "2.0",
                f"{today:%d/%m/%Y}",
                "A, M",
                "Reco team",
                "Design Ver2.0: Part D (TC-V2-01..07) compares config_versions 4–7; simulation, "
                "replay and live check run each version with its own formulas; tag check; "
                f"config {live['active_config']} active; recommendations updated.",
            ],
        ]
    )
    r.page_break()

    # I --------------------------------------------------------------------------------
    r.heading("I. Introduction", 1, roman="I")
    r.heading("1. Purpose", 2)
    r.para(
        f"This report runs the evaluation plan of {DESIGN}, Section 6, as a set of test cases with "
        "explicit pass criteria, and records the results. It answers three questions:"
    )
    r.bullets(
        [
            "Dish vectors: which LLM (OpenAI, Gemini, Claude) produces the most correct, stable and "
            "affordable taste vectors with the production prompt, ontology and JSON schema.",
            "Ranking formula: what each layer (Wilson, Personalized, UCB) and each coefficient "
            "(β_u, β_s, k, k′, z, γ, explicit_norm) contributes, how config_versions 1–4 compare, and "
            "whether the running service learns and ranks as designed.",
            "Design Ver2.0: whether the formula changes of config_versions 5–7 fix what the Ver1.1 "
            "report found, and what they cost.",
        ]
    )
    r.heading("2. Scope", 2)
    r.table(
        ["Part", "Section", "What is tested", "Test cases"],
        [
            ["A", "IV", "Dish-vector generation by LLMs", "TC-LLM-01..06"],
            ["B", "V", "Ranking formula on simulated users", "TC-SIM-01..08"],
            ["C", "VI", "Stored data and the live reco state", "TC-DATA-01..04"],
            ["D", "VII", "Formula changes of Design Ver2.0 (config_versions 5–7)", "TC-V2-01..07"],
        ],
        "Scope of the evaluation",
        widths=[1.4, 1.8, 8.4, 4.4],
    )
    r.heading("3. References", 2)
    r.bullets(
        [
            f"{DESIGN} (algorithm, ontology, evaluation plan §6, config_versions §3.5).",
            "Recommendation_Evaluation_Report_Ver1.1 (29/11/2026, config 4).",
            "Report4_Software Design Specification_Ver1.3; ANGI_API_Design_Ver1.8 (RECO-01..09, RM-13, "
            "REV-01); ANGI_Data_Dictionary_Ver1.2.",
            "angi-reco/evaluation (scripts that produce every number in this report).",
        ]
    )
    r.heading("4. Definitions", 2)
    r.table(
        ["Term", "Meaning"],
        [
            [
                "NDCG@10",
                "Quality of the top 10: the gain of each dish (its like probability) "
                "discounted by position, divided by the best possible top 10. 1 = perfect.",
            ],
            [
                "Precision@10",
                "Share of the top 10 that belongs to the user's best 20% of candidates.",
            ],
            ["Coverage@10", "Share of all dishes that appear in at least one user's top 10."],
            ["Novelty@10", "Share of the top 10 that the user has never been shown."],
            ["AUC", "Probability that a liked dish scores above a disliked one; 0.5 = chance."],
            ["Spearman ρ", "Rank correlation between two orderings of the dishes."],
            [
                "Paired difference",
                "Difference between two variants measured on the same simulated "
                "world or the same users, which removes the variation between worlds or users.",
            ],
            [
                "95% interval",
                "Mean ± half-width of the t-interval over seeds (simulation), or the "
                "2.5–97.5 percentiles of a bootstrap (stored data).",
            ],
            [
                "Pass / Fail / Blocked / Info",
                "Criterion met / not met / could not run (missing input) "
                "/ informative test without a criterion.",
            ],
        ],
        "Definitions",
        widths=[3.6, 12.4],
    )

    # II -------------------------------------------------------------------------------
    r.heading("II. Test Environment and Data", 1, roman="II")
    r.heading("1. Environment", 2)
    pipe = live["pipeline"]
    r.table(
        ["Component", "Version / setting"],
        [
            [
                "Recommendation service",
                f"angi-reco (FastAPI), local; active config_version {pipe['active_config']}",
            ],
            [
                "Backend",
                "angi-backend (ASP.NET Core), local; outbox worker delivers FEEDBACK_CREATED "
                "to RECO-04",
            ],
            [
                "Database",
                "PostgreSQL 16 + pgvector; schemas core (backend) and recommendation (reco)",
            ],
            [
                "Dish vectors",
                f"{sim['settings']['dishes']} dishes, ontology 12 dimensions, generated "
                f"by {llm['production_model']}",
            ],
            [
                "Evaluation code",
                "angi-reco/evaluation (Python 3.13, numpy, matplotlib, python-docx)",
            ],
        ],
        "Test environment",
        widths=[4.4, 11.6],
    )
    r.table(
        ["config_version", "Parameters", "Purpose"],
        [
            [str(v) + (" (active)" if v == live["active_config"] else ""), *row]
            for v, row in CONFIG_ROWS.items()
        ],
        "Algorithm configurations",
        widths=[2.8, 8.4, 4.8],
    )
    r.heading("2. Test data", 2)
    s = sim["settings"]
    r.table(
        ["Data set", "Content", "Used by"],
        [
            [
                "LLM sample",
                f"{llm['sample_size']} dishes with distinct names from 928, fixed random "
                "sample (seed 42)",
                "Part A",
            ],
            [
                "Simulated users",
                f"{s['users']} users × {s['seeds']} seeds, {s['sessions']} sessions, "
                "known taste (Section V.1)",
                "Part B",
            ],
            [
                "Development events",
                f"{rep['events'] - pipe['virtual_feedbacks']} likes / dislikes of "
                "the team's test accounts",
                "Part C",
            ],
            [
                "Virtual users",
                f"{live['virtual_users']} accounts virtual.userNNN@angi.test: "
                f"{pipe['virtual_feedbacks']} likes / dislikes on their roadmap items and "
                f"{pipe['virtual_reviews']} restaurant reviews over 60 days, written by "
                "scripts/seed_virtual_users.py through the same tables, trigger and outbox as real "
                "users; their true taste is stored",
                "Part C",
            ],
        ],
        "Test data sets",
        widths=[3.4, 10.0, 2.6],
    )

    # III ------------------------------------------------------------------------------
    r.heading("III. Test Summary", 1, roman="III")
    every = cases["all"]
    count = {st: sum(1 for c in every if c.status == st) for st in (PASS, FAIL, BLOCKED, INFO)}
    r.table(
        ["Status", "Test cases"],
        [[st, str(n)] for st, n in count.items()] + [["Total", str(len(every))]],
        "Results by status",
        widths=[4, 4],
        status_col=0,
    )
    r.table(
        ["Test ID", "Title", "Status"],
        [[c.id, c.title, c.status] for c in every],
        "Test case summary",
        widths=[3.0, 10.6, 2.4],
        status_col=2,
    )
    r.heading("Conclusion", 2)
    r.bullets(cases["conclusion"])

    # IV -------------------------------------------------------------------------------
    r.heading("IV. Part A – Dish Vector Generation", 1, roman="IV")
    r.heading("1. Method", 2)
    r.bullets(
        [
            "Same system prompt and strict JSON schema as production (app/services/dish_scorer.py): "
            "12 keys, each value in {0, 0.25, 0.5, 0.75, 1}. OpenAI and Gemini through Chat "
            "Completions (Gemini through its OpenAI-compatible endpoint); Claude through the "
            "Anthropic SDK with structured output, effort low.",
            "Every dish is generated 3 times by every model.",
        ]
    )
    r.heading("2. Results", 2)
    rows = []
    for key, p in llm["providers"].items():
        st = p["stability"]
        rows.append(
            [
                f"{LABEL.get(key, key)} ({p['model']})",
                str(p["calls"]),
                f"{p['failure_rate'] * 100:.1f}%",
                f"{p['latency_p50_s']:.2f} / {p['latency_p95_s']:.2f}",
                f"{p['mean_input_tokens']:.0f} / {p['mean_output_tokens']:.0f}",
                "–"
                if p["cost_per_1000_dishes_usd"] is None
                else f"{p['cost_per_1000_dishes_usd']:.2f}",
                f"{st['mean_std']:.3f}",
                f"{st['identical_vector_rate'] * 100:.1f}%",
            ]
        )
    for key in llm["not_run"]:
        rows.append([LABEL.get(key, key), "not run", "–", "–", "–", "–", "–", "no API key"])
    r.table(
        [
            "Model",
            "Calls",
            "Failed",
            "Latency p50 / p95 (s)",
            "Tokens in / out",
            "USD / 1000 dishes",
            "Mean std",
            "Same vector ×3",
        ],
        rows,
        "Validity, cost and stability per model",
        size=9,
    )
    r.figure(figs["stability"], "Standard deviation over 3 generations, per ontology dimension")
    rows = [
        [
            LABEL.get(k, k),
            f"{p['vs_production']['mae']:.3f}",
            f"{p['vs_production']['within_0_25'] * 100:.1f}%",
            f"{p['vs_production']['mean_spearman']:.2f}",
            f"{p['vs_production']['mean_cosine']:.4f}",
        ]
        for k, p in llm["providers"].items()
        if p["vs_production"].get("n")
    ]
    r.table(
        ["Model", "MAE", "Within one step", "Mean Spearman", "Mean cosine"],
        rows,
        "Agreement with the stored production vectors (first generation)",
    )
    rules = [c["rule"] for c in next(iter(llm["providers"].values()))["keyword_checks"]]
    rows = []
    for i, rule in enumerate(rules):
        row = [rule]
        for p in llm["providers"].values():
            c = p["keyword_checks"][i]
            row.append(
                "–" if c["pass_rate"] is None else f"{c['pass_rate'] * 100:.0f}% (n = {c['n']})"
            )
        rows.append(row)
    r.table(["Rule", *[LABEL.get(k, k) for k in llm["providers"]]], rows, "Keyword sanity checks")
    if llm["pairwise"]:
        r.table(
            ["Pair", "MAE", "Mean Spearman", "Mean cosine"],
            [
                [
                    k.replace("~", " ↔ "),
                    f"{m['mae']:.3f}",
                    f"{m['mean_spearman']:.2f}",
                    f"{m['mean_cosine']:.4f}",
                ]
                for k, m in llm["pairwise"].items()
            ],
            "Agreement between models",
        )
    r.heading("3. Test cases", 2)
    for case in cases["llm"]:
        r.test_case(case)

    # V --------------------------------------------------------------------------------
    r.heading("V. Part B – Ranking Formula on Simulated Users", 1, roman="V")
    r.heading("1. Simulation model", 2)
    r.bullets(
        [
            f"Dishes: the {s['dishes']} real dish vectors. Each dish has a hidden quality "
            "q ~ N(0, 1) shared by all users; restaurant rating = q + noise sets the backend's order.",
            "Users: a hidden taste (mean of 3 random dish vectors, 30% eat no chili, plus noise). "
            "P(like) = sigmoid(1.5 · (z(cos(taste, dish)) + 0.5·q + η)), η ~ N(0, 0.5) being taste the "
            "12-dimension ontology cannot express.",
            "Half of the users answer the survey: initial vector = taste + noise with 3 dimensions "
            "unanswered, m = 6. The others start without a vector (m = 0).",
            f"Each session: {s['candidates']} random candidates in rating order, the top {s['top_k']} "
            f"shown (impressions for UCB), a like / dislike on each shown dish with probability "
            f"{s['engage']}, applied exactly as RECO-04.",
            "Measured after 0, 1, 2, 4, 7 and 10 sessions on a fixed set of 80 candidates per user. "
            f"{s['seeds']} seeds; mean ± half-width of the 95% t-interval; comparisons paired on the "
            "same world.",
        ]
    )
    r.heading("2. Results", 2)
    final = str(s["sessions"])
    rows = []
    for name in sim["baselines"]:
        a, b = sim["results"][name]["0"], sim["results"][name][final]
        rows.append(
            [
                name,
                f"{a['ndcg@10'][0]:.3f}",
                f"{b['ndcg@10'][0]:.3f} ± {b['ndcg@10'][1]:.3f}",
                f"{b['precision@10'][0]:.3f}",
                f"{b['coverage@10'][0]:.3f}",
                f"{b['novelty@10'][0]:.3f}",
            ]
        )
    r.table(
        [
            "Variant",
            "NDCG@10 (session 0)",
            f"NDCG@10 (session {final})",
            "Precision@10",
            "Coverage@10",
            "Novelty@10",
        ],
        rows,
        "Baselines and ablation",
        size=9,
    )
    r.figure(figs["curves"], "NDCG@10 by session (bands: 95% interval)")
    rows = []
    for group, names in sim["sweeps"].items():
        for name in names:
            d = sim["paired_vs_config_1"][name]
            rows.append(
                [
                    group,
                    name,
                    *(
                        f"{d[m][0]:+.3f} ± {d[m][1]:.3f}"
                        for m in ("ndcg@10", "coverage@10", "novelty@10")
                    ),
                ]
            )
    r.table(
        ["Coefficient", "Value", "ΔNDCG@10", "ΔCoverage@10", "ΔNovelty@10"],
        rows,
        f"One-at-a-time sweeps, paired difference with config 1 after {final} sessions",
        size=9,
    )
    r.figure(
        figs["sweeps"],
        "ΔNDCG@10 against config 1 per coefficient (error bars: 95% interval)",
        width_cm=16.5,
    )
    r.figure(figs["gamma"], "Trade-off of γ (UCB) between accuracy and novelty")
    names = [n for n in sens["policies"] if n != sens["reference"]]
    rows = []
    for w in sens["worlds"]:
        ref = w["policies"][sens["reference"]]
        rows.append(
            [
                f"{w['users']} users, quality {w['quality_weight']:g}",
                f"{ref['ndcg@10'][0]:.3f} / {ref['coverage@10'][0]:.3f}",
                *(
                    f"{w['policies'][n]['delta_ndcg'][0]:+.3f} ± "
                    f"{w['policies'][n]['delta_ndcg'][1]:.3f}"
                    for n in names
                ),
            ]
        )
    r.table(
        ["World", "config 1 NDCG / coverage", *names],
        rows,
        "Robustness: paired ΔNDCG@10 against config 1 in six worlds",
        size=8,
    )
    rows = [
        [
            f,
            f"{v[0]:.3f} ± {v[1]:.3f}",
            f"{sim['conversation_floor_paired_vs_0'][f][0]:+.3f} ± "
            f"{sim['conversation_floor_paired_vs_0'][f][1]:.3f}",
        ]
        for f, v in sim["conversation_floor"].items()
    ]
    r.table(
        ["conversation_m_min", "NDCG@10", "Difference with no floor"],
        rows,
        "Conversation m floor for a new user",
        widths=[4.4, 5, 5.4],
    )
    r.heading("3. Test cases", 2)
    for case in cases["sim"]:
        r.test_case(case)

    # VI -------------------------------------------------------------------------------
    r.heading("VI. Part C – Stored Data and the Live Reco State", 1, roman="VI")
    r.heading("1. Method", 2)
    r.bullets(
        [
            "The 300 virtual users were written to schema core like real users (roadmap items, "
            "dish_feedbacks, restaurant_reviews); the backend's outbox delivered every feedback to "
            "reco, which applied it with config_version 4. The learned state (Implicit, user "
            f"vectors) was then rebuilt from the events with the rules of config "
            f"{live['active_config']} (scripts/rebuild_learned_state.py).",
            "Replay: the stored events are replayed in time order through the RECO-04 updates, "
            "scoring each dish before its event.",
            "Live state: the user vectors, implicit scores, dish_stats and impressions that reco "
            "actually stored are read back and ranked with app.services.scoring.rank_candidates; "
            "the virtual users' true taste gives the ground truth.",
        ]
    )
    r.heading("2. Results", 2)
    rows = [
        [n, f"{v['auc']:.3f}", f"[{v['ci95'][0]:.3f}; {v['ci95'][1]:.3f}]"]
        for n, v in rep["variants"].items()
    ]
    r.table(
        ["Variant", "AUC", "95% interval"],
        rows,
        f"Replay of {rep['events']} events: AUC on the later {rep['test_events']}",
        widths=[8.4, 2.6, 5.0],
    )
    rows = [
        [n, str(b["users"]), f"{b['rho']:.3f}", f"{b['baseline']:.3f}", str(b["negative_vectors"])]
        for n, b in live["learning"]["by_feedback"].items()
    ]
    r.table(
        [
            "Feedback per user",
            "Users",
            "Spearman (learned vector)",
            "Spearman (population mean)",
            "Negative vectors",
        ],
        rows,
        "Learning of user vectors against the true taste",
    )
    r.figure(
        figs["learning"],
        "Learned user vector against the population reference, by amount of feedback",
        width_cm=14,
    )
    rows = []
    for n, v in live["ranking"].items():
        rows.append(
            [
                n,
                f"{v['ndcg@10'][0]:.3f}",
                f"[{v['ndcg@10'][1]:.3f}; {v['ndcg@10'][2]:.3f}]",
                f"{v['paired_vs_active'][0]:+.3f}",
                f"{v['coverage@10']:.3f}",
            ]
        )
    r.table(
        ["Variant", "NDCG@10", "95% interval", "Δ vs active", "Coverage@10"],
        rows,
        "Ranking with the live state of reco",
        size=9,
    )
    r.heading("3. Test cases", 2)
    for case in cases["data"]:
        r.test_case(case)

    # VII ------------------------------------------------------------------------------
    part_d(r, sim, rep, live, cases)

    # VIII-X ---------------------------------------------------------------------------
    r.heading("VIII. Recommendations", 1, roman="VIII")
    r.bullets(cases["recommendations"])
    r.heading("IX. Limitations", 1, roman="IX")
    r.bullets(cases["limitations"])
    r.heading("X. Re-running the Tests", 1, roman="X")
    r.para(
        'In angi-reco, with pip install -e ".[dev,eval]", DATABASE_URL pointing to the database '
        "and the services running:"
    )
    r.code(
        [
            "CORE_URL=postgresql://angi_backend:backend_dev@localhost:5432/angi",
            "python -m evaluation.llm_compare sample          # once: fixes the 80 dishes",
            "python -m evaluation.llm_compare run --repeats 3 # only the missing calls",
            "python -m evaluation.llm_compare metrics",
            "python -m evaluation.simulate",
            "python -m evaluation.simulate --sensitivity",
            "python scripts/seed_virtual_users.py seed --core-database-url $CORE_URL",
            "python -m scripts.rebuild_learned_state --activate 7   # the version to evaluate",
            "python -m evaluation.replay                      # after the outbox delivered",
            "python -m evaluation.live_check --core-database-url $CORE_URL",
            "python -m evaluation.report_docx",
        ]
    )
    r.para(
        "Gemini and Claude: EVAL_GEMINI_API_KEY + EVAL_GEMINI_MODEL and EVAL_ANTHROPIC_API_KEY "
        "(EVAL_CLAUDE_MODEL defaults to claude-opus-5-5). Gold labels: copy "
        "evaluation/data/gold/_template.csv to <annotator>.csv and fill the 12 dimensions. "
        "scripts/seed_virtual_users.py clean removes the virtual users."
    )

    # appendix -------------------------------------------------------------------------
    r.heading("Appendix A. Per-dimension agreement with the production vectors", 1, roman="A")
    keys = list(llm["providers"])
    rows = []
    for dim in DIMENSIONS:
        row = [dim]
        for key in keys:
            pd = llm["providers"][key]["vs_production"].get("per_dim", {}).get(dim, {})
            rho = pd.get("spearman")
            row.append(f"{pd.get('mae', 0):.3f} / {'–' if rho is None else f'{rho:.2f}'}")
        rows.append(row)
    r.table(
        ["Dimension", *[f"{LABEL.get(k, k)}: MAE / Spearman" for k in keys]],
        rows,
        "Per-dimension agreement",
        widths=[4, 8],
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    r.doc.save(out)
    print(f"-> {out}")


def part_d(r: Report, sim: dict, rep: dict, live: dict, cases: dict) -> None:
    r.heading("VII. Part D – Design Ver2.0 (config_versions 5–7)", 1, roman="VII")
    r.heading("1. Method", 2)
    r.bullets(
        [
            "Simulation (Section V.1): configs 4–7 run on the same worlds with their own formulas "
            "and learning rules; the code checks itself against app.services.scoring for each "
            "version before it runs.",
            "First feedback: after the last session every user likes, then dislikes, one dish of "
            "the eval set never rated; the dish's rank is compared before and after.",
            "Truth check: configs 6 and 7 also run in worlds whose true taste is the cosine around "
            "the mean dish or the Euclidean distance, not the plain cosine.",
            "Tag check: on the live data, a user without survey likes 5 dishes carrying one tag of "
            "core.dish_tags; each version learns and ranks every orderable dish with its params "
            "from algorithm_configs, p₀ from dish_stats and the mean dish vector, as RECO-05 does.",
            "Replay: the stored events, with each version's formulas and learning (Section VI.1).",
        ]
    )
    r.heading("2. Results", 2)
    final = str(sim["settings"]["sessions"])
    rows = []
    for name in sim["versions"]:
        d = sim["paired_vs_config_4"][name]
        rows.append(
            [
                name,
                f"{sim['results'][name][final]['ndcg@10'][0]:.3f}",
                *(
                    f"{d[m][0]:+.3f} ± {d[m][1]:.3f}"
                    for m in ("ndcg@10", "ndcg@10_survey", "coverage@10", "novelty@10")
                ),
            ]
        )
    r.table(
        ["Version", "NDCG@10", "ΔNDCG@10", "ΔNDCG@10 surveyed", "ΔCoverage@10", "ΔNovelty@10"],
        rows,
        f"Config_versions in the simulation, paired difference with config 4 after {final} sessions",
        size=9,
    )
    rows = [
        [
            name,
            f"{sim['first_feedback'][name]['like_moves_down'][0] * 100:.1f}%",
            f"{sim['first_feedback'][name]['dislike_moves_up'][0] * 100:.1f}%",
            f"{sim['results'][name][final]['vectors_out_of_range'][0] * 100:.1f}%",
            f"{sim['results'][name][final]['p0'][0]:.3f}",
        ]
        for name in sim["versions"]
    ]
    r.table(
        [
            "Version",
            "First like moves dish down",
            "First dislike moves dish up",
            "User vectors outside [0, 1]",
            "p₀ at the end",
        ],  # fmt: skip
        rows,
        "Direction of a first feedback and range of the user vectors (simulation)",
        size=9,
    )
    rows = []
    for truth, t in sim["truth_check"].items():
        d = t["config 7 - config 6"]
        rows.append(
            [
                {
                    "cosine": "Plain cosine (Part B)",
                    "centered": "Cosine around the mean dish",
                    "euclid": "Euclidean distance",
                }[truth],  # fmt: skip
                f"{t['config 6']['ndcg@10'][0]:.3f}",
                *(f"{d[m][0]:+.3f} ± {d[m][1]:.3f}" for m in ("ndcg@10", "coverage@10")),
            ]
        )
    r.table(
        ["True taste", "Config 6 NDCG@10", "ΔNDCG@10 (7 − 6)", "ΔCoverage@10 (7 − 6)"],
        rows,
        "Config 7 against config 6 under three definitions of the true taste",
        widths=[5.6, 3.2, 3.6, 3.6],
    )
    tag = live["tag_check"]
    keys = list(tag["mean"])
    rows = [
        [name, f"{v['base_rate']:.2f}", *(f"{v[k]:.2f}" for k in keys)]
        for name, v in tag["tags"].items()
    ]
    rows.append(["Mean", "", *(f"{tag['mean'][k]:.3f}" for k in keys)])
    r.table(
        ["Tag liked", "Share of dishes", *keys],
        rows,
        f"Share of the top {tag['top']} carrying the liked tag (live data, {tag['draws']} draws per "
        "tag)",
        size=9,
    )
    rv = rep["variants"]
    r.table(
        ["Version", "AUC", "95% interval"],
        [
            [n, f"{rv[n]['auc']:.3f}", f"[{rv[n]['ci95'][0]:.3f}; {rv[n]['ci95'][1]:.3f}]"]
            for n in sim["versions"]
        ],
        f"Replay of {rep['events']} events per config_version",
        widths=[8.4, 2.6, 5.0],
    )
    r.heading("3. Test cases", 2)
    for case in cases["v2"]:
        r.test_case(case)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    build(parser.parse_args().out)


if __name__ == "__main__":
    main()
