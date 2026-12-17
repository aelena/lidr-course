"""The documents a client would attach, made on the spot."""

import io
from collections.abc import Sequence

from docx import Document
from fpdf import FPDF

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def pdf(*pages: str, password: str | None = None) -> bytes:
    """A PDF with one page per text; without texts, a blank page, as a scan looks to a reader."""
    document = FPDF()
    document.set_font("helvetica", size=12)
    for page in pages or ("",):
        document.add_page()
        if page:
            document.multi_cell(0, 8, page)
    if password:
        document.set_encryption(owner_password=password, user_password=password)
    return bytes(document.output())


def scan(text: str) -> bytes:
    """A PDF whose text is a picture: only a model that looks at the page can read it."""
    from PIL import Image, ImageDraw, ImageFont

    picture = Image.new("RGB", (1200, 400), "white")
    ImageDraw.Draw(picture).multiline_text((40, 40), text, "black", ImageFont.load_default(40))
    document = FPDF()
    document.add_page()
    document.image(picture, w=180)
    return bytes(document.output())


def docx(*paragraphs: str, table: Sequence[Sequence[str]] = (), after: str = "") -> bytes:
    """A Word document: some paragraphs, a table and one more paragraph."""
    document = Document()
    for text in paragraphs:
        document.add_paragraph(text)
    if table:
        grid = document.add_table(len(table), len(table[0]))
        for row, texts in zip(grid.rows, table, strict=True):
            for cell, text in zip(row.cells, texts, strict=True):
                cell.text = text
    if after:
        document.add_paragraph(after)
    content = io.BytesIO()
    document.save(content)
    return content.getvalue()
