"""Unit tests for text cleaner and recursive character chunker."""

from app.ingestion.chunker import chunk_documents
from app.ingestion.cleaner import clean_text
from app.ingestion.loaders import LoadedDocument


def test_clean_text_normalizes_whitespace_and_control_chars() -> None:
    """Verify control characters, repeated spaces, and excess newlines are cleaned."""
    raw = "Hello\x00   world!\r\n\r\n\r\n\tSecond\t\tline."
    cleaned = clean_text(raw)
    assert "\x00" not in cleaned
    assert "\r" not in cleaned
    assert "Hello world!" in cleaned
    assert "\n\n\n" not in cleaned
    assert "Second line." in cleaned


def test_chunk_documents_splits_with_overlap_and_metadata() -> None:
    """Verify long text splits into overlapping chunks preserving source metadata."""
    text = ("Enterprise GenAI policy guidelines apply to all teams. " * 25).strip()
    docs = [
        LoadedDocument(
            text=text,
            metadata={"source": "handbook.pdf", "file_type": "pdf", "page": 2},
        )
    ]

    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 2
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[0].metadata["source"] == "handbook.pdf"
    assert chunks[0].metadata["page"] == 2
    assert chunks[0].metadata["chunk_id"] == "handbook.pdf_loc2_c0"
    assert chunks[1].metadata["chunk_index"] == 1
