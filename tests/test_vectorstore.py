"""Integration test for embedding and persistent ChromaDB storage."""

from pathlib import Path

from app.embeddings.embedder import embedder
from app.ingestion.chunker import chunk_documents
from app.ingestion.loaders import load_document
from app.vectorstore.chroma_store import ChromaStore


def test_embed_and_search_sample_docs(tmp_path: Path) -> None:
    """Verify sample docs can be embedded, stored, queried, and deleted."""
    store = ChromaStore(persist_dir=str(tmp_path / "chroma_test"))

    sample_dir = Path("data/sample_docs")
    docs = load_document(sample_dir / "policy.txt")
    docs += load_document(sample_dir / "faqs.json")
    chunks = chunk_documents(docs)

    embeddings = embedder.embed_texts([c.text for c in chunks])
    added = store.add_chunks(chunks, embeddings)
    assert added == len(chunks)
    assert store.count() == len(chunks)

    query_vec = embedder.embed_query("How many days of paid annual leave do employees get?")
    hits = store.query(query_vec, top_k=2)
    assert len(hits) > 0
    assert "20 days" in hits[0]["text"]
    assert hits[0]["metadata"]["source"] == "policy.txt"

    deleted = store.delete_document("policy.txt")
    assert deleted >= 1
