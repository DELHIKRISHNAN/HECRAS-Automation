"""Phase 9: write the README, the report and the CV bullets from the result files.

Usage: python scripts/build_report.py

Needs reportlab (free): python -m pip install reportlab
"""

import re
import sys
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    Flowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Table,
    TableStyle,
)

from rivermae.config import ROOT
from rivermae.evaluate.report import fill

FOLDER = ROOT / "report"
MARGIN = 20 * mm
WIDTH = A4[0] - 2 * MARGIN - 12  # reportlab keeps 6 points free on each side
INK, MUTED, RULE = (
    colors.HexColor("#191919"),
    colors.HexColor("#555555"),
    colors.HexColor("#bbbbbb"),
)
BODY = ParagraphStyle(
    "body", fontName="Times-Roman", fontSize=11, leading=13.2, textColor=INK, spaceAfter=5
)
STYLES = {
    "# ": ParagraphStyle(
        "title", BODY, fontName="Helvetica-Bold", fontSize=17, leading=21, spaceAfter=4
    ),
    "## ": ParagraphStyle(
        "h1",
        BODY,
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=15,
        spaceBefore=7,
        spaceAfter=3,
    ),
    "### ": ParagraphStyle(
        "h2", BODY, fontName="Helvetica-Bold", fontSize=11, leading=13, spaceBefore=4, spaceAfter=3
    ),
    "- ": ParagraphStyle("item", BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.5),
}
CAPTION = ParagraphStyle("caption", BODY, fontSize=9.5, leading=11.4, textColor=MUTED, spaceAfter=7)
CELL = ParagraphStyle("cell", BODY, fontSize=10, leading=12, spaceAfter=0)


def inline(text: str) -> str:
    """Bold and italic text."""
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))
    return re.sub(r"^\*(.+)\*$", r"<i>\1</i>", text)


def table(lines: list[str]) -> Table:
    """A Markdown table with thin lines."""
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    head = [Paragraph(f"<b>{inline(cell)}</b>", CELL) for cell in rows[0]]
    body = [[Paragraph(inline(cell), CELL) for cell in row] for row in rows[2:]]
    first = 0.34
    rest = (1 - first) / (len(head) - 1)
    result = Table([head, *body], [WIDTH * share for share in [first] + [rest] * (len(head) - 1)])
    result.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
                ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
                ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    result.spaceAfter = 4
    return result


def figure(path: str) -> Image:
    """A figure as wide as the text."""
    width, height = ImageReader(str(ROOT / path)).getSize()
    return Image(str(ROOT / path), WIDTH, WIDTH * height / width)


def parts(text: str) -> list[Flowable]:
    """Turn the small part of Markdown that the report uses into a layout."""
    result: list[Flowable] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        if lines[0].startswith("|"):
            result.append(table(lines))
        elif match := re.match(r"!\[.*\]\((.+)\)", block):
            result.append(figure(match.group(1)))
        elif block.startswith("*") and not block.startswith("**"):
            # A caption must stay on the page of its table or figure.
            result[-1] = KeepTogether([result[-1], Paragraph(inline(block), CAPTION)])
        elif block.startswith("- "):
            style = STYLES["- "]
            result += [Paragraph(inline(x[2:]), style, bulletText="\u2022") for x in lines]
        elif mark := next((m for m in STYLES if block.startswith(m)), None):
            heading = Paragraph(inline(block[len(mark) :]), STYLES[mark])
            heading.keepWithNext = True
            result.append(heading)
        else:
            result.append(Paragraph(inline(block), BODY))
    return result


def footer(canvas: Canvas, document: SimpleDocTemplate) -> None:
    """Page number."""
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(A4[0] - MARGIN, 11 * mm, f"{document.page}")


def main() -> None:
    """Write all three texts."""
    (ROOT / "README.md").write_text(
        fill(FOLDER / "README.template.md"), encoding="utf-8", newline="\n"
    )
    (FOLDER / "cv_bullets.md").write_text(
        fill(FOLDER / "cv_bullets.template.md"), encoding="utf-8", newline="\n"
    )
    document = SimpleDocTemplate(
        str(FOLDER / "report.pdf"), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=17 * mm, bottomMargin=18 * mm, author="Delhi Krishnan S",
        title="Can a masked transformer fill in missing river cross-sections?", invariant=1,
    )  # fmt: skip
    document.build(parts(fill(FOLDER / "report.template.md")), footer, footer)
    print(f"README.md, report/cv_bullets.md and report/report.pdf ({document.page} pages)")


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit(__doc__)
    main()
