"""Recursive character text chunker with overlap and source metadata."""

from dataclasses import dataclass, field
from pydoc import doc
from pydoc import doc
from typing import Any

from app.config import settings
from app.ingestion.cleaner import clean_text
from app.ingestion.loaders import LoadedDocument


@dataclass
class TextChunk:
    """Single chunk ready for embedding and vector storage."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split text into overlapping chunks preferring natural separators."""
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", ". ", " "]
    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            best_break = -1
            for sep in separators:
                idx = text.rfind(sep, start, end)
                if idx > start:
                    best_break = idx + len(sep)
                    break
            if best_break != -1:
                end = best_break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = end - chunk_overlap
        start = next_start if next_start > start else end

    return chunks


def chunk_documents(
    docs: list[LoadedDocument],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Clean and chunk LoadedDocument objects into TextChunk objects."""
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    all_chunks: list[TextChunk] = []
    for doc in docs:
        cleaned = clean_text(doc.text)
        if not cleaned:
            continue

        pieces = _split_text(cleaned, chunk_size=size, chunk_overlap=overlap)
        source = str(doc.metadata.get("source", "unknown"))
        sheet = doc.metadata.get("sheet")
        location = doc.metadata.get("page") or doc.metadata.get("row") or 0
        sheet_part = f"_{sheet}" if sheet else ""

        for idx, piece in enumerate(pieces):
            chunk_id = f"{source}{sheet_part}_loc{location}_c{idx}"
            meta = dict(doc.metadata)
            meta["chunk_id"] = chunk_id
            meta["chunk_index"] = idx
            all_chunks.append(TextChunk(chunk_id=chunk_id, text=piece, metadata=meta))

    return all_chunks
