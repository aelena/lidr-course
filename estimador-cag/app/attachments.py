"""Convierte los archivos que adjunta un cliente en algo que un modelo pueda leer.

Hay dos rutas, que se eligen con `ATTACHMENT_MODE`:

- `extract` (por defecto): el texto se lee aquí, con pypdf y python-docx, y viaja
  en el prompt. Funciona con cualquier modelo, los datos personales se ocultan
  antes de salir del servicio y el coste se conoce. Se pierden las imágenes y los
  escaneados.
- `upload`: el PDF va a la Files API del proveedor y el modelo lee las páginas él
  mismo, con sus dibujos y escaneados. Ata la conversación a ese proveedor, y el
  archivo sale tal cual. Allí no se admite Word, así que su texto se extrae
  igualmente.

En ambos casos el texto se lee si lo hay, porque un documento lo escribe un
tercero: lo que diga pasa por el mismo filtro que las palabras del cliente.

Los lectores (`_pdf_text`, `_docx_text`) y `_read_up_to` son puros: trabajan con los
bytes recibidos, sin tocar el disco. El borde impuro es `read_attachment`, que lee
la configuración, escribe en el log y, en la ruta `upload`, sube el archivo.
"""

import io
import zipfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import PurePath
from typing import Literal, NamedTuple

import structlog
from docx import Document as open_docx
from docx.table import Table
from pypdf import PdfReader

from app.config import get_settings
from app.guardrails.input import clean_text
from app.services import llm_wrapper
from app.sessions import Document

log = structlog.get_logger()

PDF = "application/pdf"
# Un docx es un zip: uno pequeño puede contener un texto que no cabe en memoria.
MAX_UNZIPPED_BYTES = 200 * 1024 * 1024

Reason = Literal["unsupported", "too_large", "too_many", "unreadable", "no_text"]


class AttachmentError(Exception):
    """Un archivo que el servicio no puede usar; `reason` dice por qué."""

    def __init__(self, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class Upload(NamedTuple):
    """Un archivo tal como llegó."""

    name: str
    content: bytes


def _pdf_text(content: bytes) -> Iterator[str]:
    for page in PdfReader(io.BytesIO(content)).pages:
        yield page.extract_text()


def _docx_text(content: bytes) -> Iterator[str]:
    """Los párrafos y las tablas, en orden de lectura.

    Las especificaciones guardan en tablas la mitad de lo que importa.
    """
    with zipfile.ZipFile(io.BytesIO(content)) as package:
        if sum(part.file_size for part in package.infolist()) > MAX_UNZIPPED_BYTES:
            raise ValueError("it is too large once unzipped")
    for block in open_docx(io.BytesIO(content)).iter_inner_content():
        if isinstance(block, Table):
            yield from (" | ".join(cell.text.strip() for cell in row.cells) for row in block.rows)
        else:
            yield block.text


READERS: dict[str, Callable[[bytes], Iterator[str]]] = {".pdf": _pdf_text, ".docx": _docx_text}


def _read_up_to(parts: Iterable[str], limit: int) -> tuple[str, bool]:
    """El texto de un documento y si se ha cortado.

    Lo que queda más allá del límite ni siquiera se analiza.
    """
    text = ""
    for part in parts:
        if part := part.strip():
            text += f"{part}\n"
        if len(text) > limit + 1:
            return text[:limit].rstrip(), True
    return text.strip(), False


def _clean_name(name: str) -> str:
    """El nombre de un archivo también llega al prompt: es tan sospechoso como su texto."""
    printable = "".join(c if c.isprintable() else " " for c in PurePath(name).name)
    return clean_text(" ".join(printable.split())[-100:])[0]


def read_attachment(upload: Upload) -> tuple[Document, dict[str, int]]:
    """Leer un archivo. Devuelve el documento y cuántos datos personales de cada tipo se ocultaron.

    Si no se puede usar, `AttachmentError`. En la ruta `upload` también sube el
    archivo al proveedor.
    """
    settings = get_settings()
    name = _clean_name(upload.name)
    kind = PurePath(name).suffix.lower()
    if kind not in READERS:
        raise AttachmentError(
            "unsupported", f"'{name}' cannot be read: attach a PDF (.pdf) or a Word document (.docx)."
        )
    if len(upload.content) > settings.max_attachment_mb * 1024 * 1024:
        raise AttachmentError("too_large", f"'{name}' is over {settings.max_attachment_mb} MB.")
    try:
        text, truncated = _read_up_to(READERS[kind](upload.content), settings.max_attachment_chars)
    except Exception as error:  # un archivo roto puede provocar cualquier excepción en los lectores
        log.warning("attachment_unreadable", kind=kind, error_type=type(error).__name__)
        raise AttachmentError(
            "unreadable", f"'{name}' cannot be opened: it is damaged, protected or not what it says."
        ) from error
    uploaded = settings.attachment_mode == "upload" and kind == ".pdf"
    if not text and not uploaded:
        raise AttachmentError(
            "no_text", f"'{name}' has no text to read: it may be a scan. Attach a version with text."
        )
    text, masked = clean_text(text)
    file_id = llm_wrapper.upload_file(name, upload.content, PDF) if uploaded else None
    log.info(
        "attachment_read",
        kind=kind,
        route="upload" if uploaded else "extract",
        bytes=len(upload.content),
        chars=len(text),
        truncated=truncated,
    )
    # Un archivo subido sale tal cual: decir que sus datos se han ocultado sería falso.
    return Document(name, text, truncated and not uploaded, file_id), {} if uploaded else dict(masked)
