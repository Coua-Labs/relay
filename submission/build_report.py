"""Build the course PDF from its editable Markdown source (requires ReportLab)."""
from argparse import ArgumentParser
from html import escape
from pathlib import Path
import re

from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parent
NAVY, TEAL, INK, MUTED, PALE = map(HexColor, ('#102434', '#006862', '#172C39', '#415968', '#EDF4F5'))
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 54
WIDTH = PAGE_WIDTH - 2 * MARGIN
FONT_DIRS = [(Path('C:/Windows/Fonts'), 'arial.ttf', 'arialbd.ttf'),
             (Path('/usr/share/fonts/truetype/liberation2'), 'LiberationSans-Regular.ttf', 'LiberationSans-Bold.ttf')]
for directory, regular, bold in FONT_DIRS:
    if (directory / regular).is_file():
        pdfmetrics.registerFont(TTFont('CourseSans', str(directory / regular)))
        pdfmetrics.registerFont(TTFont('CourseSans-Bold', str(directory / bold)))
        pdfmetrics.registerFontFamily('CourseSans', normal='CourseSans', bold='CourseSans-Bold')
        break
else:
    raise FileNotFoundError('Install Arial or Liberation Sans to rebuild the report.')


def style(name, size, leading, *, color=INK, font='Helvetica', before=0, after=0):
    return ParagraphStyle(name, fontName=font.replace('Helvetica','CourseSans'), fontSize=size, leading=leading, textColor=color,
                          spaceBefore=before, spaceAfter=after, alignment=TA_LEFT)


TITLE = style('title', 33, 37, color=white, font='Helvetica-Bold', after=20)
COVER_LINE = style('cover-line', 14, 20, color=white, after=9)
PAGE_TITLE = style('page-title', 24, 28, color=NAVY, font='Helvetica-Bold', after=17)
HEADING = style('heading', 14, 18, color=TEAL, font='Helvetica-Bold', before=11, after=6)
BODY = style('body', 10.5, 15.5, after=10)
CELL = style('cell', 9.5, 13)
HEADER = style('header', 9.5, 13, color=white, font='Helvetica-Bold')


def markup(line):
    line = escape(line).replace('→', '&#8594;')
    line = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', line)
    return re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2" color="#006862"><u>\1</u></a>', line)


class Architecture(Flowable):
    """Editable vector diagram for the host and guest architecture."""

    def __init__(self):
        super().__init__()
        self.width, self.height = WIDTH, 217

    def draw(self):
        c = self.canv

        def box(x, y, w, h, title, subtitle):
            c.setFillColor(PALE)
            c.roundRect(x, y, w, h, 7, stroke=0, fill=1)
            c.setFillColor(NAVY)
            c.setFont('Helvetica-Bold', 11)
            c.drawString(x+11, y+h-18, title)
            c.setFillColor(MUTED)
            c.setFont('Helvetica', 9)
            c.drawString(x+11, y+h-34, subtitle)

        def arrow(x1, y1, x2, y2):
            from math import atan2, cos, sin
            c.setStrokeColor(TEAL)
            c.setLineWidth(1.1)
            c.line(x1, y1, x2, y2)
            a = atan2(y2-y1, x2-x1)
            for side in (-0.48, 0.48):
                c.line(x2, y2, x2-7*cos(a+side), y2-7*sin(a+side))

        c.setFillColor(TEAL)
        c.setFont('Helvetica-Bold', 9)
        c.drawString(8, 202, 'WINDOWS HOST')
        c.drawString(322, 202, 'COLAB GUEST')
        box(8, 147, 175, 45, 'Host files', 'Corpus, model and validation')
        box(8, 81, 175, 46, 'CPU coordinator', 'Scheduler, AdamW and commit')
        box(8, 17, 175, 46, 'RTX worker', 'Local examples and cache')
        box(322, 81, 154, 46, 'T4 worker', 'Authorized examples and cache')
        arrow(85, 147, 85, 127)
        arrow(85, 81, 85, 63)
        arrow(109, 63, 109, 81)
        arrow(183, 111, 322, 111)
        arrow(322, 93, 183, 93)
        c.setFont('Helvetica', 8)
        c.setFillColor(MUTED)
        c.drawString(194, 119, 'Private HTTPS inputs and adapter')
        c.drawString(194, 79, 'Gradient sum and count')
        c.drawString(120, 69, 'Local work and receipts')
        c.drawString(8, 2, 'Figure 1. Both gradients use the same committed adapter version.')


def table(lines):
    rows = [[part.strip() for part in line.strip('|').split('|')] for line in lines]
    rows = [row for row in rows if not all(re.fullmatch(r':?-+:?', cell) for cell in row)]
    widths = [WIDTH / len(rows[0])] * len(rows[0])
    if rows[0][0] == 'Mode':
        widths = [WIDTH * .43, WIDTH * .17, WIDTH * .17, WIDTH * .23]
    formatted = [[Paragraph(markup(cell), HEADER if i == 0 else CELL) for cell in row]
                 for i, row in enumerate(rows)]
    result = Table(formatted, colWidths=widths, repeatRows=1, hAlign='LEFT')
    result.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), NAVY),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [PALE, white]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 7),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
    ]))
    return result


def build(source, output):
    story = []
    for page_index, page in enumerate(source.read_text(encoding='utf-8').split('<!-- page -->')):
        if page_index:
            story.append(PageBreak())
        else:
            story.append(Spacer(1, 27))
        for block in re.split(r'\n\s*\n', page.strip()):
            if block == '<!-- architecture -->':
                story.append(Architecture())
            elif block.startswith('|'):
                story.extend([table(block.splitlines()), Spacer(1, 11)])
            elif block.startswith('## '):
                if not page_index:
                    story.append(Spacer(1, 26))
                story.append(Paragraph(markup(block[3:]), HEADING))
            elif block.startswith('# '):
                story.append(Paragraph(markup(block[2:]), PAGE_TITLE if page_index else TITLE))
            elif block.startswith('- '):
                for line in block.splitlines():
                    story.append(Paragraph(markup(line[2:]), BODY, bulletText='•'))
            else:
                descriptor = COVER_LINE if page_index == 0 and len(story) < 5 else BODY
                story.append(Paragraph(markup(block.replace('\n', ' ')), descriptor))

    def chrome(c, doc):
        if doc.page == 1:
            c.setFillColor(NAVY)
            c.rect(0, PAGE_HEIGHT-253, PAGE_WIDTH, 253, fill=1, stroke=0)
            c.setFillColor(HexColor('#83DCDA'))
            c.setFont('Helvetica-Bold', 9)
            c.drawString(MARGIN+6, PAGE_HEIGHT-42, 'SE-315  /  CLOUD COMPUTING')
        else:
            c.setFillColor(TEAL)
            c.setFont('Helvetica-Bold', 9)
            c.drawString(MARGIN+6, PAGE_HEIGHT-35, 'SE-315  /  DISTRIBUTED GPU TRAINING')
        c.setStrokeColor(PALE)
        c.line(MARGIN+6, 43, PAGE_WIDTH-MARGIN-6, 43)
        c.setFillColor(MUTED)
        c.setFont('Helvetica', 8)
        c.drawString(MARGIN+6, 29, 'Annan Khan  /  506644  /  BESE-15')
        c.drawRightString(PAGE_WIDTH-MARGIN-6, 29, str(doc.page))

    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=56, bottomMargin=52, title='Distributed GPU Training over the Internet',
                            author='Annan Khan')
    doc.build(story, onFirstPage=chrome, onLaterPages=chrome)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--source', type=Path, default=ROOT/'SE315-Report.md')
    parser.add_argument('--output', type=Path, default=ROOT/'SE315-Report.pdf')
    args = parser.parse_args()
    build(args.source, args.output)
