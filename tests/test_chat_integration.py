"""Integration test: real route + real pipeline, fake retriever and LLM."""

from typing import Any

from fastapi.testclient import TestClient

import app.rag.pipeline as pipeline_module
from app.api import routes_chat
from app.main import app
from app.rag.pipeline import RAGPipeline


class _FakeRetriever:
    def retrieve(self, question: str, top_k: int | None = None) -> list[dict[str, Any]]:
        return [
            {
                "text": "Employees get 15 sick days per year.",
                "score": 0.9,
                "chunk_id": "c1",
                "metadata": {"source": "sick_leave.txt", "page": 1},
            },
            {
                "text": "Remote work needs manager approval.",
                "score": 0.6,
                "chunk_id": "c2",
                "metadata": {"source": "remote_work.docx", "page": 1},
            },
        ]


class _FakeLLM:
    model = "fake-model"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "Employees get 15 sick days [1]. Also see [9]."


def test_chat_uses_real_pipeline_end_to_end(monkeypatch) -> None:
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline_module, "log_rag_event", lambda **kw: captured.append(kw))
    pipeline = RAGPipeline(ret=_FakeRetriever(), llm=_FakeLLM(), enable_logging=True)
    monkeypatch.setattr(routes_chat, "rag_pipeline", pipeline)

    client = TestClient(app)
    res = client.post(
        "/chat",
        json={"question": "How many sick days?"},
        headers={"X-Request-ID": "test-123"},
    )
    assert res.status_code == 200
    body = res.json()
    assert "[9]" not in body["answer"]  # invalid citation stripped
    assert [c["id"] for c in body["citations"]] == [1]  # only the cited source
    assert res.headers["X-Request-ID"] == "test-123"
    assert captured[0]["request_id"] == "test-123"  # request ID reached the log
    assert captured[0]["guardrails"]["invalid_citations"] == [9]