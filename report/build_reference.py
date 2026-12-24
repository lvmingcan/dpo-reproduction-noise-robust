"""Create the reference DOCX used by Pandoc for Chinese report styling."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent

BODY_LATIN = "Times New Roman"
BODY_CJK = "宋体"
HEAD_LATIN = "Times New Roman"
HEAD_CJK = "黑体"


def set_east_asia(style, font_name: str) -> None:
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), style.font.name or BODY_LATIN)
    rfonts.set(qn("w:hAnsi"), style.font.name or BODY_LATIN)
    rfonts.set(qn("w:eastAsia"), font_name)


def add_style(doc, name, *, size, cjk, latin=BODY_LATIN, bold=False, align=None, before=0, after=0,
              line=None, first_indent=None, color=(0, 0, 0)):
    style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    style.base_style = doc.styles["Normal"]
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(*color)
    set_east_asia(style, cjk)
    pf = style.paragraph_format
    if align is not None:
        pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if line is not None:
        pf.line_spacing = line
    if first_indent is not None:
        pf.first_line_indent = Cm(first_indent)
    return style


def main() -> None:
    src = HERE / "pandoc_reference_default.docx"
    doc = Document(src)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_LATIN
    normal.font.size = Pt(11)
    set_east_asia(normal, BODY_CJK)

    for name in ["Body Text", "First Paragraph"]:
        style = doc.styles[name]
        style.font.name = BODY_LATIN
        style.font.size = Pt(11)
        set_east_asia(style, BODY_CJK)
        pf = style.paragraph_format
        pf.line_spacing = 1.5
        pf.space_before = Pt(0)
        pf.space_after = Pt(3)
        pf.first_line_indent = Cm(0.78)

    compact = doc.styles["Compact"]
    compact.font.name = BODY_LATIN
    compact.font.size = Pt(11)
    set_east_asia(compact, BODY_CJK)

    for name, size, before, after in [
        ("Heading 1", 16, 18, 8),
        ("Heading 2", 14, 14, 6),
        ("Heading 3", 12, 10, 4),
        ("Heading 4", 11, 8, 3),
    ]:
        style = doc.styles[name]
        style.font.name = HEAD_LATIN
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        set_east_asia(style, HEAD_CJK)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.first_line_indent = Cm(0)

    for name in ["Caption", "Image Caption", "Table Caption"]:
        style = doc.styles[name]
        style.font.name = BODY_LATIN
        style.font.size = Pt(9.5)
        style.font.color.rgb = RGBColor(70, 70, 70)
        set_east_asia(style, BODY_CJK)
        style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        style.paragraph_format.space_before = Pt(3)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.first_line_indent = Cm(0)

    for name in ["Figure", "Captioned Figure"]:
        style = doc.styles[name]
        style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        style.paragraph_format.space_before = Pt(6)
        style.paragraph_format.space_after = Pt(0)

    add_style(doc, "CoverTitle", size=28, cjk=HEAD_CJK, latin=HEAD_LATIN, bold=True,
              align=WD_ALIGN_PARAGRAPH.CENTER, before=72, after=12)
    add_style(doc, "CoverSubtitle", size=18, cjk=HEAD_CJK, latin=HEAD_LATIN, bold=False,
              align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=36, color=(45, 65, 100))
    add_style(doc, "CoverMeta", size=14, cjk=BODY_CJK, align=WD_ALIGN_PARAGRAPH.CENTER,
              before=3, after=3, line=1.5)
    add_style(doc, "CoverSmall", size=12, cjk=BODY_CJK, align=WD_ALIGN_PARAGRAPH.CENTER,
              before=6, after=6)
    add_style(doc, "TableNote", size=9, cjk=BODY_CJK, before=3, after=6, color=(90, 90, 90))

    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.4)
    section.left_margin = Cm(2.7)
    section.right_margin = Cm(2.5)

    out = HERE / "pandoc_reference.docx"
    doc.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
