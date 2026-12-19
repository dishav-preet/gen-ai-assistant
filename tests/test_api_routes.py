"""Integration tests for document management and chat API routes."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.api import routes_chat, routes_documents
from app.main import app
from app.vectorstore.chroma_store import ChromaStore

client = TestClient(app)


def test_document_upload_list_and_delete(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify uploading, listing, and deleting a document via the API."""
    temp_store = ChromaStore(persist_dir=str(tmp_path / "chroma_api_test"))
    monkeypatch.setattr(routes_documents, "vector_store", temp_store)

    file_content = b"Employees receive 15 sick days per calendar year."
    upload_res = client.post(
        "/documents/upload",
        files={"file": ("sick_leave.txt", file_content, "text/plain")},
    )
    assert upload_res.status_code == 200
    data = upload_res.json()
    assert data["filename"] == "sick_leave.txt"
    assert data["chunks_indexed"] >= 1

    list_res = client.get("/documents")
    assert list_res.status_code == 200
    docs = list_res.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["source"] == "sick_leave.txt"

    del_res = client.delete("/documents/sick_leave.txt")
    assert del_res.status_code == 200
    assert del_res.json()["deleted_source"] == "sick_leave.txt"

    missing_res = client.delete("/documents/sick_leave.txt")
    assert missing_res.status_code == 404


def test_chat_endpoint_returns_answer_and_citations(monkeypatch: Any) -> None:
    """Verify /chat returns the structured RAG response."""

    class _FakePipeline:
        def ask(
            self,
            question: str,
            top_k: int | None = None,
            request_id: str | None = None,
        ) -> dict[str, Any]:
            return {
                "answer": "Employees get 15 sick days [1].",
                "citations": [{"id": 1, "source": "sick_leave.txt", "location": "page=1"}],
                "prompt_version": "v1",
                "model": "fake-groq-model",
            }

    monkeypatch.setattr(routes_chat, "rag_pipeline", _FakePipeline())

    res = client.post("/chat", json={"question": "How many sick days?"})
    assert res.status_code == 200
    body = res.json()
    assert "[1]" in body["answer"]
    assert len(body["citations"]) == 1
    assert body["citations"][0]["source"] == "sick_leave.txt"