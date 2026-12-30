"""Los documentos que adjuntaría un cliente, hechos sobre la marcha."""

import io
from collections.abc import Sequence

from docx import Document
from fpdf import FPDF

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def pdf(*pages: str, password: str | None = None) -> bytes:
    """Un PDF con una página por texto; sin textos, una en blanco, como se lee un escaneado."""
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
    """Un PDF cuyo texto es una imagen: solo puede leerlo un modelo que mire la página."""
    from PIL import Image, ImageDraw, ImageFont

    picture = Image.new("RGB", (1200, 400), "white")
    ImageDraw.Draw(picture).multiline_text((40, 40), text, "black", ImageFont.load_default(40))
    document = FPDF()
    document.add_page()
    document.image(picture, w=180)
    return bytes(document.output())


def docx(*paragraphs: str, table: Sequence[Sequence[str]] = (), after: str = "") -> bytes:
    """Un documento de Word: unos párrafos, una tabla y un párrafo más."""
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
