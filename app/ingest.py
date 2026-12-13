"""Turn PDFs into overlapping text chunks that remember where they came from."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class Chunk:
    doc_id: str
    page: int
    text: str


def _clean(text: str) -> str:
    text = text.replace("­", "")          # soft hyphens from PDF exports
    text = re.sub(r"-\n(\w)", r"\1", text)     # re-join words split across lines
    return re.sub(r"\s+", " ", text).strip()


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split on sentence boundaries where possible, keeping chunks near `size` chars."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sentence in sentences:
        while len(sentence) > size:            # very long sentence: hard split
            head, sentence = sentence[:size], sentence[size - overlap:]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if len(current) + len(sentence) + 1 <= size:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if current else ""
            current = f"{tail} {sentence}".strip()
    if current:
        chunks.append(current)
    return [c for c in chunks if c.strip()]


def pdf_to_chunks(data: bytes, doc_id: str, size: int = 800, overlap: int = 150) -> list[Chunk]:
    reader = PdfReader(io.BytesIO(data))
    chunks: list[Chunk] = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        for piece in split_text(text, size, overlap):
            chunks.append(Chunk(doc_id=doc_id, page=page_no, text=piece))
    return chunks
