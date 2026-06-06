import io
import re
from typing import Generator
from app.core.config import settings


def extract_text(file_bytes: bytes, file_type: str) -> str:
    """Extract plain text from PDF, DOCX, or TXT."""
    if file_type == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if file_type in ("docx", "doc"):
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    # Plain text fallback
    return file_bytes.decode("utf-8", errors="replace")


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> list[str]:
    """Split text into overlapping chunks by word count."""
    size = chunk_size or settings.chunk_size
    ovlp = overlap or settings.chunk_overlap

    words = text.split()
    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = min(start + size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start += size - ovlp

    return chunks


def count_tokens(text: str) -> int:
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return len(text.split())
