"""Document parsing utilities for resumes and job descriptions.

The parser accepts local file paths and Streamlit uploaded file objects. PDF
extraction uses pdfplumber first because it handles layout-heavy resumes well,
then falls back to PyPDF2.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Iterable


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized representation of a parsed upload."""

    name: str
    text: str
    extension: str
    word_count: int
    source: str = "upload"


def _file_name(file_obj: str | Path | BinaryIO) -> str:
    if isinstance(file_obj, (str, Path)):
        return Path(file_obj).name
    return getattr(file_obj, "name", "uploaded_document")


def _read_bytes(file_obj: str | Path | BinaryIO) -> bytes:
    if isinstance(file_obj, (str, Path)):
        return Path(file_obj).read_bytes()

    position = None
    if hasattr(file_obj, "tell") and hasattr(file_obj, "seek"):
        try:
            position = file_obj.tell()
            file_obj.seek(0)
        except Exception:
            position = None

    data = file_obj.read()

    if hasattr(file_obj, "seek") and position is not None:
        try:
            file_obj.seek(position)
        except Exception:
            pass

    return data if isinstance(data, bytes) else bytes(data)


def _extract_pdf_with_pdfplumber(data: bytes) -> str:
    try:
        import pdfplumber
    except ImportError:
        return ""

    pages: list[str] = []
    try:
        with pdfplumber.open(BytesIO(data)) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text(x_tolerance=1, y_tolerance=3) or "")
    except Exception:
        return ""
    return "\n".join(pages).strip()


def _extract_pdf_with_pypdf2(data: bytes) -> str:
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        return ""

    pages: list[str] = []
    try:
        reader = PdfReader(BytesIO(data))
        for page in reader.pages:
            pages.append(page.extract_text() or "")
    except Exception:
        return ""
    return "\n".join(pages).strip()


def extract_text_from_pdf(file_obj: str | Path | BinaryIO) -> str:
    """Extract text from a PDF using pdfplumber with a PyPDF2 fallback."""

    data = _read_bytes(file_obj)
    text = _extract_pdf_with_pdfplumber(data)
    if not text:
        text = _extract_pdf_with_pypdf2(data)
    return text.strip()


def extract_text_from_docx(file_obj: str | Path | BinaryIO) -> str:
    """Extract paragraph and table text from a DOCX file."""

    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError(
            "python-docx is required for DOCX parsing. Install requirements.txt."
        ) from exc

    data = _read_bytes(file_obj)
    document = Document(BytesIO(data))

    parts: list[str] = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)

    return "\n".join(part for part in parts if part).strip()


def extract_text_from_txt(file_obj: str | Path | BinaryIO) -> str:
    """Extract text from a plain text file."""

    data = _read_bytes(file_obj)
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore").strip()


def extract_text_from_file(file_obj: str | Path | BinaryIO) -> str:
    """Route a file to the right extractor based on extension."""

    extension = Path(_file_name(file_obj)).suffix.lower()
    if extension == ".pdf":
        return extract_text_from_pdf(file_obj)
    if extension == ".docx":
        return extract_text_from_docx(file_obj)
    if extension == ".txt":
        return extract_text_from_txt(file_obj)
    raise ValueError(f"Unsupported file type: {extension or 'unknown'}")


def parse_document(file_obj: str | Path | BinaryIO, source: str = "upload") -> ParsedDocument:
    """Parse one document and return normalized metadata."""

    name = _file_name(file_obj)
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"{name} is not supported. Use PDF, DOCX, or TXT.")

    text = extract_text_from_file(file_obj)
    return ParsedDocument(
        name=name,
        text=text,
        extension=extension,
        word_count=len(text.split()),
        source=source,
    )


def parse_documents(files: Iterable[str | Path | BinaryIO], source: str = "upload") -> list[ParsedDocument]:
    """Parse multiple documents and skip empty uploads."""

    parsed: list[ParsedDocument] = []
    for file_obj in files:
        document = parse_document(file_obj, source=source)
        if document.text.strip():
            parsed.append(document)
    return parsed


def load_documents_from_folder(folder: str | Path, source: str = "sample") -> list[ParsedDocument]:
    """Load supported sample documents from a folder."""

    folder_path = Path(folder)
    if not folder_path.exists():
        return []

    files = sorted(
        path
        for path in folder_path.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return parse_documents(files, source=source)


def save_uploaded_file(file_obj: BinaryIO, destination_dir: str | Path) -> Path:
    """Persist an uploaded file for audit/debug workflows."""

    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / _file_name(file_obj)
    target.write_bytes(_read_bytes(file_obj))
    return target
