"""The capstone report look, taken from Report4 (Software Design Specification) itself.

The builder opens Report4 as a template, removes its content and keeps what makes the reports look
alike: styles (Heading 1 dark red 18 pt, Heading 2 14 pt, Heading 3 13 pt, Times New Roman 11 pt
body), the ● bullet list, A4 with 2.54 cm margins, a cover page without footer, and the footer
"<report name> ⇥ Page X / Y" with a rule above it. On top of that, the conventions of the reports
are reproduced: captions under the table or figure, centered, 10 pt, blue 2F5496; table headers on
light orange FCE4D6; the change log with its FFE8E1 header and brown 6E2500 titles.
"""

import copy
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

FONT = "Times New Roman"
RED = RGBColor(0xC0, 0x00, 0x00)
CAPTION_BLUE = RGBColor(0x2F, 0x54, 0x96)
TOC_BLUE = RGBColor(0x2E, 0x75, 0xB5)
LOG_BROWN = RGBColor(0x6E, 0x25, 0x00)
HEADER_FILL = "FCE4D6"
LOG_FILL = "FFE8E1"
CODE_FILL = "F2F2F2"
TEXT_WIDTH_DXA = 9026  # A4 minus 2 × 2.54 cm, as in Report4
BULLET_NUM_ID = "2"  # Report4's ● list
STATUS_FILL = {"Pass": "E2EFDA", "Fail": "F8CBAD", "Blocked": "FFF2CC", "Info": "DDEBF7"}


def find_template(docs_dir: Path) -> Path:
    candidates = sorted(docs_dir.glob("Report4_*.docx"))
    if not candidates:
        raise SystemExit(f"No Report4_*.docx in {docs_dir}: it is the format template.")
    return candidates[-1]


class Report:
    def __init__(self, template: Path, footer_text: str) -> None:
        self.doc = Document(str(template))
        self.section = ""
        self.tables = 0
        self.figures = 0
        self._clear(footer_text)

    # template ------------------------------------------------------------------------
    def _clear(self, footer_text: str) -> None:
        body = self.doc.element.body
        # The first section (cover page: no footer on its first page, then the report footer)
        # becomes the only section of the new document.
        first = next(p for p in body.iter(qn("w:sectPr")))
        sect = copy.deepcopy(first)
        for child in list(body):
            body.remove(child)
        body.append(sect)
        # Drop the images, headers, footers and links of the old content; keep styles, numbering,
        # settings and the footer the kept section still references.
        part = self.doc.part
        xml = part.element.xml
        removable = ("/image", "/header", "/footer", "/hyperlink")
        for r_id, rel in list(part.rels.items()):
            if rel.reltype.endswith(removable) and f'"{r_id}"' not in xml:
                part.rels.pop(r_id)
        for section in self.doc.sections:
            for p in section.footer.paragraphs:
                texts = [t for t in p._p.iter(qn("w:t"))]
                if texts and texts[0].text.strip():
                    texts[0].text = footer_text
        self._drop_embedded_fonts()
        settings = self.doc.settings.element
        if settings.find(qn("w:updateFields")) is None:
            update = OxmlElement("w:updateFields")
            update.set(qn("w:val"), "true")
            settings.append(update)
        self.doc.core_properties.title = footer_text

    def _drop_embedded_fonts(self) -> None:
        """Report4 embeds its fonts (about 8 MB). Times New Roman is on every machine, so the
        evaluation report does not embed any."""
        settings = self.doc.settings.element
        for tag in ("w:embedTrueTypeFonts", "w:embedSystemFonts", "w:saveSubsetFonts"):
            for el in settings.findall(qn(tag)):
                settings.remove(el)
        font_rel = next(
            (r for r in self.doc.part.rels.values() if r.reltype.endswith("/fontTable")), None
        )
        if font_rel is None:
            return
        font_part = font_rel.target_part
        root = etree.fromstring(font_part.blob)
        for tag in ("w:embedRegular", "w:embedBold", "w:embedItalic", "w:embedBoldItalic"):
            for el in list(root.iter(qn(tag))):
                el.getparent().remove(el)
        font_part._blob = etree.tostring(
            root, xml_declaration=True, encoding="UTF-8", standalone=True
        )
        for r_id, rel in list(font_part.rels.items()):
            if rel.reltype.endswith("/font"):
                font_part.rels.pop(r_id)

    # runs ----------------------------------------------------------------------------
    @staticmethod
    def _font(
        run,
        size: float | None = None,
        bold: bool | None = None,
        italic: bool | None = None,
        color: RGBColor | None = None,
    ) -> None:
        run.font.name = FONT
        rpr = run._r.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(attr), FONT)
        if size is not None:
            run.font.size = Pt(size)
        if bold is not None:
            run.bold = bold
        if italic is not None:
            run.italic = italic
        if color is not None:
            run.font.color.rgb = color

    @staticmethod
    def _spacing(p, before: float = 0, after: float = 0, line: float | None = None) -> None:
        pf = p.paragraph_format
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        if line is not None:
            pf.line_spacing = line

    def text(self, p, value: str, **style) -> None:
        self._font(p.add_run(value), **style)

    # blocks --------------------------------------------------------------------------
    def blank(self) -> None:
        self._spacing(self.doc.add_paragraph())

    def heading(self, text: str, level: int, roman: str | None = None) -> None:
        if roman:
            self.section, self.tables, self.figures = roman, 0, 0
        p = self.doc.add_paragraph()
        style = OxmlElement("w:pStyle")
        style.set(qn("w:val"), f"Heading{level}")  # style ids of the template
        p._p.get_or_add_pPr().insert(0, style)
        self._font(p.add_run(text))
        if level == 1:
            self._spacing(p, before=12, after=6)
        else:
            self._spacing(p, before=8, after=4)

    def para(
        self,
        text: str = "",
        bold_prefix: str | None = None,
        size: float | None = None,
        align=None,
        italic: bool = False,
        after: float = 6,
    ):
        p = self.doc.add_paragraph()
        self._spacing(p, after=after)
        if bold_prefix:
            self._font(p.add_run(bold_prefix), size=size, bold=True)
        if text:
            self._font(p.add_run(text), size=size, italic=italic)
        if align is not None:
            p.alignment = align
        return p

    def label(self, text: str) -> None:
        """Bold italic 12 pt line introducing a block, as in Report4 ("Package descriptions")."""
        p = self.doc.add_paragraph()
        self._spacing(p, before=4, after=2)
        self._font(p.add_run(text), size=12, bold=True, italic=True)

    def bullets(self, items: list[str]) -> None:
        for i, item in enumerate(items):
            p = self.doc.add_paragraph()
            ppr = p._p.get_or_add_pPr()
            num = OxmlElement("w:numPr")
            ilvl = OxmlElement("w:ilvl")
            ilvl.set(qn("w:val"), "0")
            num_id = OxmlElement("w:numId")
            num_id.set(qn("w:val"), BULLET_NUM_ID)
            num.append(ilvl)
            num.append(num_id)
            ppr.insert(0, num)
            p.paragraph_format.left_indent = Cm(0.95)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            self._spacing(p, after=6 if i == len(items) - 1 else 2)
            self._font(p.add_run(item))

    def code(self, lines: list[str]) -> None:
        """Commands in a one-cell table on a light grey background."""
        t, widths = self._new_table(1, None)
        cell = t.add_row().cells[0]
        cell.width = Cm(widths[0])
        self._shade(cell, CODE_FILL)
        for i, line in enumerate(lines):
            p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            self._spacing(
                p, before=3 if i == 0 else 0, after=3 if i == len(lines) - 1 else 0, line=1.0
            )
            run = p.add_run(line)
            self._font(run, size=9)
            fonts = run._r.get_or_add_rPr().find(qn("w:rFonts"))
            for attr in ("w:ascii", "w:hAnsi", "w:cs"):
                fonts.set(qn(attr), "Consolas")
        self.blank()

    def caption(self, kind: str, title: str) -> str:
        if kind == "Table":
            self.tables += 1
            label = f"Table {self.section} - {self.tables}."
        else:
            self.figures += 1
            label = f"Figure {self.section} - {self.figures}."
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._spacing(p, before=6, after=12)
        self._font(p.add_run(f"{label} {title}"), size=10, color=CAPTION_BLUE)
        return label

    # tables --------------------------------------------------------------------------
    @staticmethod
    def _shade(cell, fill: str) -> None:
        props = cell._tc.get_or_add_tcPr()
        shading = OxmlElement("w:shd")
        shading.set(qn("w:val"), "clear")
        shading.set(qn("w:color"), "auto")
        shading.set(qn("w:fill"), fill)
        props.append(shading)

    @staticmethod
    def _repeat_header(row) -> None:
        props = row._tr.get_or_add_trPr()
        flag = OxmlElement("w:tblHeader")
        flag.set(qn("w:val"), "true")
        props.append(flag)

    @staticmethod
    def _keep_row_together(row) -> None:
        props = row._tr.get_or_add_trPr()
        flag = OxmlElement("w:cantSplit")
        flag.set(qn("w:val"), "true")
        props.append(flag)

    @staticmethod
    def _keep_together(t, whole: bool) -> None:
        """Keep a short table on one page and its caption under it; for a long table, never leave
        the header row alone at the bottom of a page."""
        last = len(t.rows) - 1
        for i, row in enumerate(t.rows):
            if whole or i < 2 or i == last:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        p.paragraph_format.keep_with_next = True

    def _new_table(self, cols: int, widths: list[float] | None):
        t = self.doc.add_table(rows=0, cols=cols)
        tbl_pr = t._tbl.tblPr
        tbl_pr.style = "TableGrid"  # style id of the template; inserted in schema order
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        width = tbl_pr.find(qn("w:tblW"))
        width.set(qn("w:w"), str(TEXT_WIDTH_DXA))
        width.set(qn("w:type"), "dxa")
        if widths is None:
            widths = [TEXT_WIDTH_DXA / 567 / cols] * cols  # cm
        else:
            scale = (TEXT_WIDTH_DXA / 567) / sum(widths)
            widths = [w * scale for w in widths]
        return t, widths

    def _cell(
        self,
        cell,
        value: str,
        width: float,
        size: float,
        bold: bool = False,
        center: bool = False,
        color: RGBColor | None = None,
        fill: str | None = None,
    ):
        cell.width = Cm(width)
        p = cell.paragraphs[0]
        self._spacing(p, before=2, after=2, line=1.0)
        if center:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._font(p.add_run(str(value)), size=size, bold=bold, color=color)
        if fill:
            self._shade(cell, fill)

    def table(
        self,
        header: list[str],
        rows: list[list[str]],
        caption: str | None,
        widths: list[float] | None = None,
        status_col: int | None = None,
        size: float = 10.5,
    ) -> None:
        t, widths = self._new_table(len(header), widths)
        head = t.add_row()
        self._repeat_header(head)
        for i, text in enumerate(header):
            self._cell(
                head.cells[i], text, widths[i], size, bold=True, center=True, fill=HEADER_FILL
            )
        for row in rows:
            r = t.add_row()
            self._keep_row_together(r)
            for i, text in enumerate(row):
                status = status_col is not None and i == status_col and text in STATUS_FILL
                self._cell(
                    r.cells[i],
                    text,
                    widths[i],
                    size,
                    bold=status,
                    center=status,
                    fill=STATUS_FILL[text] if status else None,
                )
        self._keep_together(t, whole=len(rows) <= 22)
        if caption:
            self.caption("Table", caption)
        else:
            self.blank()

    def change_log(self, rows: list[list[str]]) -> None:
        header = ["Version", "Date", "A*\nM, D", "In charge", "Change Description"]
        t, widths = self._new_table(len(header), [1.8, 2.4, 1.6, 2.6, 7.5])
        head = t.add_row()
        for i, text in enumerate(header):
            self._cell(
                head.cells[i],
                text,
                widths[i],
                12,
                bold=True,
                center=True,
                color=LOG_BROWN,
                fill=LOG_FILL,
            )
        for row in rows:
            r = t.add_row()
            for i, text in enumerate(row):
                self._cell(r.cells[i], text, widths[i], 11, center=i < 4)
        self._keep_together(t, whole=True)
        p = self.para("*A - Added M - Modified D - Deleted", size=10, italic=True)
        self._spacing(p, before=4, after=6)

    def test_case(self, case) -> None:
        self.heading(f"{case.id}: {case.title}", 3)
        t, widths = self._new_table(2, [3.4, 12.5])
        for label, value in (
            ("Test ID", case.id),
            ("Objective", case.objective),
            ("Test data", case.data),
            ("Procedure", case.procedure),
            ("Pass criterion", case.criterion),
            ("Actual result", case.result),
            ("Status", case.status),
        ):
            r = t.add_row()
            self._keep_row_together(r)
            self._cell(r.cells[0], label, widths[0], 10.5, bold=True, fill=HEADER_FILL)
            status = label == "Status"
            self._cell(
                r.cells[1],
                value,
                widths[1],
                10.5,
                bold=status,
                fill=STATUS_FILL.get(value) if status else None,
            )
        self._keep_together(t, whole=True)
        self.blank()
        if case.notes:
            self.label("Observations")
            self.bullets(case.notes)

    def figure(self, path: Path, caption: str, width_cm: float = 15.5) -> None:
        self.doc.add_picture(str(path), width=Cm(width_cm))
        p = self.doc.paragraphs[-1]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        self._spacing(p, before=6)
        self.caption("Figure", caption)

    # cover, contents ------------------------------------------------------------------
    def cover(self, logo: Path | None, title: str, subtitle: str, place_date: str) -> None:
        if logo is not None and logo.exists():
            self.doc.add_picture(str(logo), width=Cm(7.5))
            self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for _ in range(9):
            self.blank()
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._spacing(p)
        run = p.add_run(title)
        self._font(run, size=28, bold=True, color=RED)
        run.font.small_caps = True
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._spacing(p)
        self._font(p.add_run(subtitle), size=22, bold=True, color=RED)
        for _ in range(12):
            self.blank()
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._spacing(p)
        self._font(p.add_run(place_date), size=14)
        self.page_break()

    @staticmethod
    def _field(paragraph, instruction: str, placeholder: str = "") -> None:
        run = paragraph.add_run()
        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = instruction
        separate = OxmlElement("w:fldChar")
        separate.set(qn("w:fldCharType"), "separate")
        text = OxmlElement("w:t")
        text.text = placeholder
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        for element in (begin, instr, separate, text, end):
            run._r.append(element)

    def toc(self) -> None:
        p = self.doc.add_paragraph()
        self._spacing(p, after=6)
        self._font(p.add_run("Table of Contents"), size=16, bold=True, color=TOC_BLUE)
        p = self.doc.add_paragraph()
        self._field(
            p,
            'TOC \\o "1-2" \\h \\z \\u',
            "Open in Word and choose Update Field to build the table of contents.",
        )
        self.page_break()

    def page_break(self) -> None:
        p = self.doc.add_paragraph()
        self._spacing(p)
        p.add_run().add_break(WD_BREAK.PAGE)
