"""Post-process a Pandoc-generated report DOCX for print submission.

Adds a running header, page numbers (cover excluded), formats tables, and
centers display equations.  It is deliberately idempotent.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent


def add_field(paragraph, field_code: str, placeholder: str = "1", *, bold=False, size=9):
    run = paragraph.add_run()
    run.font.size = Pt(size)
    run.font.bold = bold
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = field_code
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(separate)
    run._r.append(text)
    run._r.append(end)
    return run


def set_east_asia(run, name: str = "宋体") -> None:
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)


def add_page_numbering(section) -> None:
    section.different_first_page_header_footer = True
    section.first_page_header.is_linked_to_previous = False
    section.first_page_footer.is_linked_to_previous = False

    # Start numbering at 0 so the visible body page after the cover is 1.
    pg_num_type = section._sectPr.find(qn("w:pgNumType"))
    if pg_num_type is None:
        pg_num_type = OxmlElement("w:pgNumType")
        section._sectPr.append(pg_num_type)
    pg_num_type.set(qn("w:start"), "0")

    header = section.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0]
    hp.text = "机器学习课程期末报告"
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in hp.runs:
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(110, 110, 110)
        run.font.name = "Times New Roman"
        set_east_asia(run)

    footer = section.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0]
    fp.clear()
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    prefix = fp.add_run("第 ")
    prefix.font.size = Pt(9)
    add_field(fp, "PAGE", "1")
    middle = fp.add_run(" 页 / 共 ")
    middle.font.size = Pt(9)
    add_field(fp, "NUMPAGES", "1")
    suffix = fp.add_run(" 页")
    suffix.font.size = Pt(9)
    for run in fp.runs:
        run.font.name = "Times New Roman"
        run.font.color.rgb = RGBColor(90, 90, 90)
        set_east_asia(run)


def style_tables(doc) -> None:
    for table in doc.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        # Give the wide result tables explicit, balanced columns so labels such
        # as "Preferred-FT" and "NA-DPO" do not wrap mid-word.
        ncols = len(table.columns)
        nrows = len(table.rows)
        widths = None
        if ncols == 6 and nrows == 8:  # main results table
            widths = [3.3, 1.8, 2.5, 2.3, 2.4, 2.4]
        elif ncols == 5 and nrows == 5:  # label-noise table
            widths = [3.4, 2.5, 2.5, 2.5, 2.5]
        elif ncols == 6 and nrows == 4:  # calibration table
            widths = [1.8, 2.1, 2.2, 2.3, 2.0, 1.8]
        if widths:
            table.autofit = False
            for column, width_cm in zip(table.columns, widths):
                column.width = Cm(width_cm)
            for row in table.rows:
                for cell, width_cm in zip(row.cells, widths):
                    cell.width = Cm(width_cm)
        # Tables produced by Pandoc carry the "Table" style already; ensure it.
        for row_idx, row in enumerate(table.rows):
            for cell in row.cells:
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_before = Pt(1)
                    paragraph.paragraph_format.space_after = Pt(1)
                    paragraph.paragraph_format.line_spacing = 1.0
                    if row_idx == 0:
                        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in paragraph.runs:
                        run.font.size = Pt(9)
                        run.font.name = "Times New Roman"
                        run.font.bold = row_idx == 0
                        set_east_asia(run)
        # Try to keep rows on one page; Word/LibreOffice interpret keep_with_next
        # on row paragraphs as a request to keep the table together.
        for row in table.rows[:-1]:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True
        # Repeat header row if the table spans pages.
        if table.rows:
            tr_pr = table.rows[0]._tr.get_or_add_trPr()
            if tr_pr.find(qn("w:tblHeader")) is None:
                tbl_header = OxmlElement("w:tblHeader")
                tbl_header.set(qn("w:val"), "true")
                tr_pr.append(tbl_header)


def center_display_equations(doc) -> None:
    for paragraph in doc.paragraphs:
        if "oMathPara" in paragraph._p.xml and not paragraph.text.strip():
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = None
            paragraph.paragraph_format.space_before = Pt(4)
            paragraph.paragraph_format.space_after = Pt(4)


def normalize_captions(doc) -> None:
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if paragraph.style.name == "Table Caption":
            paragraph.paragraph_format.keep_with_next = True
        if re.match(r"^表\s*\d+", text) and paragraph.style.name in {"Body Text", "First Paragraph"}:
            paragraph.style = doc.styles["Table Caption"]
            paragraph.paragraph_format.keep_with_next = True


def main() -> None:
    src_suffix = sys.argv[1] if len(sys.argv) > 1 else "DPO_report.docx"
    dst_suffix = sys.argv[2] if len(sys.argv) > 2 else "DPO_report_final.docx"
    input_path = HERE / src_suffix
    output_path = HERE / dst_suffix
    doc = Document(input_path)
    add_page_numbering(doc.sections[0])
    style_tables(doc)
    center_display_equations(doc)
    normalize_captions(doc)
    doc.save(output_path)
    print("wrote", output_path)


if __name__ == "__main__":
    main()
