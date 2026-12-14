"""Builds the test case workbook (.xlsx) of the evaluation, in the format of Report5.4.

    python -m evaluation.report_xlsx [--out ../docs/<name>.xlsx]

Sheets: Statistics (counts per part, by formula), one sheet of test cases per part, Issues (open
issues with their fix), Parameter sweeps (informative runs around config 6) and Changes (test
case IDs of Ver2.0 and Ver2.1). The test cases and their statuses come from findings.py.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from evaluation.findings import BLOCKED, FAIL, INFO, PASS, TestCase, all_cases
from evaluation.report_docx import DOCS, load

DEFAULT_OUT = DOCS / "Recommendation_Evaluation_Test_Cases_Ver2.1.xlsx"
FONT = "Arial"
NAVY, BROWN, WHITE = "FF000080", "FFB45F06", "FFFFFFFF"
STATUS_FILL = {PASS: "FFD9EAD3", FAIL: "FFF4CCCC", BLOCKED: "FFFFF2CC", INFO: "FFDCE9F8"}
THIN = Side(style="thin", color="FFBFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
PARTS = [
    ("llm", "A - Dish vectors", "LLM - Dish vectors (gpt-6-luna)"),
    ("sim", "B - Simulation", "SIM - Ranking formula, simulated users"),
    ("data", "C - Live state", "DATA - Live state and real users"),
    ("v2", "D - Ver2.0 and Agent", "V2 - Design Ver2.0 and the Agent"),
]
CASE_COLUMNS = [
    ("Test Case ID", 13),
    ("Title", 30),
    ("Objective", 36),
    ("Test Data", 36),
    ("Procedure", 48),
    ("Pass Criterion", 32),
    ("Actual Result", 52),
    ("Status", 10),
    ("Issue ID", 10),
    ("Notes", 70),
]
STATUS_COL = "H"
LAST_ROW = 200


def _header(ws, row: int, titles: list[str], fill: str) -> None:
    for col, title in enumerate(titles, start=1):
        cell = ws.cell(row=row, column=col, value=title)
        cell.font = Font(name=FONT, size=10, bold=True, color=WHITE)
        cell.fill = PatternFill("solid", fgColor=fill)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER


def _body(cell, bold: bool = False, center: bool = False) -> None:
    cell.font = Font(name=FONT, size=10, bold=bold)
    cell.alignment = Alignment(
        vertical="top", wrap_text=True, horizontal="center" if center else None
    )
    cell.border = BORDER


def _widths(ws, widths: list[float]) -> None:
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _status_colours(ws, ref: str) -> None:
    for status, fill in STATUS_FILL.items():
        ws.conditional_formatting.add(
            ref,
            CellIsRule(
                operator="equal", formula=[f'"{status}"'], fill=PatternFill("solid", bgColor=fill)
            ),
        )


def statistics(ws, version_note: str) -> None:
    ws.title = "Statistics"
    ws.merge_cells("A2:G2")
    ws["A2"] = "RECOMMENDATION EVALUATION – TEST STATISTICS"
    ws["A2"].font = Font(name=FONT, size=16, bold=True)
    meta = [
        ("Project Name", "ANGI - Culinary Discovery & Travel Platform", "Creator", "Reco team"),
        ("Project Code", "ANGI", "Reviewer/Approver", ""),
        ("Document Code", "ANGI_Recommendation_Evaluation_v2.1", "Issue Date", date.today()),
    ]
    for i, (k1, v1, k2, v2) in enumerate(meta, start=5):
        ws.merge_cells(f"C{i}:D{i}")
        ws.merge_cells(f"E{i}:F{i}")
        for col, value, bold in (
            ("B", k1, True),
            ("C", v1, False),
            ("E", k2, True),
            ("G", v2, False),
        ):
            cell = ws[f"{col}{i}"]
            cell.value = value
            cell.font = Font(name="Tahoma", size=11, bold=bold)
        if isinstance(v2, date):
            ws[f"G{i}"].number_format = "dd/mm/yyyy"
    ws["B8"] = "Notes"
    ws["B8"].font = Font(name="Tahoma", size=11, bold=True)
    ws.merge_cells("C8:H8")
    ws["C8"] = version_note
    ws["C8"].font = Font(name="Tahoma", size=10)
    ws["C8"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[8].height = 45

    _header(
        ws, 10, ["No", "Part", "Passed", "Failed", "Blocked", "Info", "Number of test cases"], NAVY
    )
    for i, (_, sheet, label) in enumerate(PARTS, start=1):
        row = 10 + i
        rng = f"'{sheet}'!${STATUS_COL}$2:${STATUS_COL}${LAST_ROW}"
        values = [
            i,
            label,
            f'=COUNTIF({rng},"{PASS}")',
            f'=COUNTIF({rng},"{FAIL}")',
            f'=COUNTIF({rng},"{BLOCKED}")',
            f'=COUNTIF({rng},"{INFO}")',
            f"=COUNTA('{sheet}'!$A$2:$A${LAST_ROW})",
        ]
        for col, value in enumerate(values, start=1):
            cell = ws.cell(row=row, column=col, value=value)
            _body(cell, center=col != 2)
    total = 11 + len(PARTS)
    ws.cell(row=total, column=2, value="Sub total")
    for col in range(3, 8):
        letter = get_column_letter(col)
        ws.cell(row=total, column=col, value=f"=SUM({letter}11:{letter}{total - 1})")
    for col in range(2, 8):
        cell = ws.cell(row=total, column=col)
        cell.font = Font(name=FONT, size=10, bold=True, color=WHITE)
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.alignment = Alignment(horizontal="center" if col > 2 else None)
        cell.border = BORDER
    rows = [
        ("Pass rate (Pass / (Pass + Fail))", f"=IFERROR(C{total}/(C{total}+D{total}),0)", "0%"),
        ("Coverage (tests run / tests)", f"=IFERROR((G{total}-E{total})/G{total},0)", "0%"),
    ]
    for j, (label, formula, fmt) in enumerate(rows, start=total + 2):
        ws.cell(row=j, column=2, value=label).font = Font(name=FONT, size=10, bold=True)
        cell = ws.cell(row=j, column=3, value=formula)
        cell.font = Font(name=FONT, size=10, bold=True)
        cell.number_format = fmt
    _widths(ws, [6, 44, 12, 12, 12, 12, 22, 8])


def case_sheet(ws, cases: list[TestCase], issue_of: dict[str, str]) -> None:
    _header(ws, 1, [t for t, _ in CASE_COLUMNS], BROWN)
    for r, case in enumerate(cases, start=2):
        values = [
            case.id,
            case.title,
            case.objective,
            case.data,
            case.procedure,
            case.criterion,
            case.result,
            case.status,
            issue_of.get(case.id, ""),
            "\n".join(f"• {n}" for n in case.notes),
        ]
        for col, value in enumerate(values, start=1):
            _body(ws.cell(row=r, column=col, value=value), bold=col in (1, 8), center=col in (8, 9))
    _widths(ws, [w for _, w in CASE_COLUMNS])
    ws.freeze_panes = "B2"
    dv = DataValidation(type="list", formula1=f'"{PASS},{FAIL},{BLOCKED},{INFO}"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"{STATUS_COL}2:{STATUS_COL}{LAST_ROW}")
    _status_colours(ws, f"{STATUS_COL}2:{STATUS_COL}{LAST_ROW}")


def issues_sheet(ws, issues: list[dict[str, str]]) -> None:
    columns = [
        ("Issue ID", 10, "id"),
        ("Title", 34, "title"),
        ("Test Case ID", 13, "test_case"),
        ("Severity", 16, "severity"),
        ("Versions", 16, "configs"),
        ("Owner", 18, "owner"),
        ("Status", 10, None),
        ("Cause", 60, "cause"),
        ("Proposed fix", 70, "fix"),
        ("Impact of the fix", 70, "impact"),
    ]
    _header(ws, 1, [c for c, _, _ in columns], BROWN)
    for r, issue in enumerate(issues, start=2):
        for col, (_, _, key) in enumerate(columns, start=1):
            value = "Open" if key is None else issue[key]
            _body(ws.cell(row=r, column=col, value=value), bold=col == 1, center=col in (1, 3, 7))
    _widths(ws, [w for _, w, _ in columns])
    ws.freeze_panes = "B2"


def sweeps_sheet(ws, sim: dict, sens: dict, notes: list[str]) -> None:
    final = str(sim["settings"]["sessions"])
    ws["A1"] = (
        "Informative runs (no pass or fail): each coefficient of config 6 changed one at a time, "
        f"paired difference with config 6 after {final} sessions, mean ± 95% half-width."
    )
    ws["A1"].font = Font(name=FONT, size=10, italic=True)
    ws.merge_cells("A1:E1")
    _header(ws, 3, ["Coefficient", "Value", "ΔNDCG@10", "ΔCoverage@10", "ΔNovelty@10"], BROWN)
    row = 4
    for group, names in sim["sweeps"].items():
        for name in names:
            d = sim["paired_vs_reference"][name]
            values = [
                group,
                name,
                *(
                    f"{d[m][0]:+.3f} ± {d[m][1]:.3f}"
                    for m in ("ndcg@10", "coverage@10", "novelty@10")
                ),
            ]
            for col, value in enumerate(values, start=1):
                _body(ws.cell(row=row, column=col, value=value), center=col > 2)
            row += 1
    row += 1
    names = [n for n in sens["policies"] if n != sens["reference"]]
    ws.cell(
        row=row, column=1, value="World sensitivity: paired ΔNDCG@10 against config 6"
    ).font = Font(name=FONT, size=10, bold=True)
    row += 1
    _header(ws, row, ["World", "Config 6 NDCG / coverage", *names], BROWN)
    for w in sens["worlds"]:
        row += 1
        ref = w["policies"][sens["reference"]]
        values = [
            f"{w['users']} users, quality weight {w['quality_weight']:g}",
            f"{ref['ndcg@10'][0]:.3f} / {ref['coverage@10'][0]:.3f}",
            *("{:+.3f} ± {:.3f}".format(*w["policies"][n]["delta_ndcg"]) for n in names),
        ]
        for col, value in enumerate(values, start=1):
            _body(ws.cell(row=row, column=col, value=value), center=col > 1)
    row += 2
    ws.cell(row=row, column=1, value="Reading").font = Font(name=FONT, size=10, bold=True)
    for note in notes:
        row += 1
        ws.cell(row=row, column=1, value=f"• {note}").font = Font(name=FONT, size=10)
    _widths(ws, [30, 30, *([20] * max(3, len(names)))])


def changes_sheet(ws, rows: list[list[str]]) -> None:
    _header(ws, 1, ["Ver2.0", "Ver2.1", "Change"], BROWN)
    for r, values in enumerate(rows, start=2):
        for col, value in enumerate(values, start=1):
            _body(ws.cell(row=r, column=col, value=value), bold=col < 3)
    _widths(ws, [22, 30, 80])


def build(out: Path) -> None:
    llm, sim, sens, rep, live = load()
    cases = all_cases(llm, sim, sens, rep, live)
    issue_of = {i["test_case"]: i["id"] for i in cases["issues"]}
    wb = Workbook()
    statistics(
        wb.active,
        "Test cases of Recommendation_Evaluation_Report_Ver2.1.docx (the report with the final "
        f"numbers). Active config_version {live['active_config']}; dish vectors by "
        f"{llm['model']}. Status: Pass / Fail / Blocked (could not run) / Info (no criterion).",
    )
    for key, sheet, _ in PARTS:
        case_sheet(wb.create_sheet(sheet), cases[key], issue_of)
    issues_sheet(wb.create_sheet("Issues"), cases["issues"])
    sweeps_sheet(wb.create_sheet("Parameter sweeps"), sim, sens, cases["appendix"])
    changes_sheet(wb.create_sheet("Changes from Ver2.0"), cases["id_changes"])
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print(f"-> {out}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    build(parser.parse_args().out)


if __name__ == "__main__":
    main()
