"""Turns the files a client attaches into something a model can read.

Two routes, chosen with `ATTACHMENT_MODE`:

- `extract` (default): the text is read here, with pypdf and python-docx, and
  travels in the prompt. It works with any model, personal data is masked before
  it leaves the service, and the cost is known. Images and scans are lost.
- `upload`: the PDF goes to the Files API of the provider and the model reads
  the pages itself, drawings and scans included. It ties the conversation to
  that provider, and the file leaves as it is. Word is not accepted there, so it
  is extracted anyway.

Either way the text is read when there is any, because a document is written by
a third party: whatever it says goes through the same guard as the client's words.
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
# A docx is a zip: a small one can hold a text that does not fit in memory.
MAX_UNZIPPED_BYTES = 200 * 1024 * 1024

Reason = Literal["unsupported", "too_large", "too_many", "unreadable", "no_text"]


class AttachmentError(Exception):
    """A file the service cannot use."""

    def __init__(self, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class Upload(NamedTuple):
    """A file as it arrived."""

    name: str
    content: bytes


def _pdf_text(content: bytes) -> Iterator[str]:
    for page in PdfReader(io.BytesIO(content)).pages:
        yield page.extract_text()


def _docx_text(content: bytes) -> Iterator[str]:
    """Paragraphs and tables in reading order: specifications keep half of what matters in tables."""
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
    """The text of a document and whether it was cut; what is past the limit is not even parsed."""
    text = ""
    for part in parts:
        if part := part.strip():
            text += f"{part}\n"
        if len(text) > limit + 1:
            return text[:limit].rstrip(), True
    return text.strip(), False


def _clean_name(name: str) -> str:
    """The name of a file reaches the prompt too, so it is as suspicious as its text."""
    printable = "".join(c if c.isprintable() else " " for c in PurePath(name).name)
    return clean_text(" ".join(printable.split())[-100:])[0]


def read_attachment(upload: Upload) -> tuple[Document, dict[str, int]]:
    """Read one file. Returns the document and the personal data masked in it."""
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
    except Exception as error:  # the parsers raise whatever a broken file makes them raise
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
    # An uploaded file leaves as it is: reporting its data as masked would be untrue.
    return Document(name, text, truncated and not uploaded, file_id), {} if uploaded else dict(masked)
