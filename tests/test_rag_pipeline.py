"""Unit tests for the RAG pipeline and citation formatting."""

from typing import Any

from app.rag.pipeline import RAGPipeline


class _FakeRetriever:
    def __init__(self, hits: list[dict[str, Any]]) -> None:
        self._hits = hits

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        return self._hits


class _FakeLLM:
    def __init__(self, reply: str) -> None:
        self.model = "fake-groq-model"
        self._reply = reply
        self.last_system_prompt = ""
        self.last_user_prompt = ""

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return self._reply


def test_rag_pipeline_formats_context_and_citations() -> None:
    """Verify retrieved chunks are numbered in the prompt and returned as citations."""
    fake_hits = [
        {
            "chunk_id": "policy.txt_loc1_c0",
            "text": "Employees get 20 days of paid annual leave.",
            "metadata": {"source": "policy.txt", "page": 1},
            "score": 0.91,
        }
    ]
    fake_llm = _FakeLLM("Employees receive 20 days of paid annual leave [1].")
    pipeline = RAGPipeline(ret=_FakeRetriever(fake_hits), llm=fake_llm)

    result = pipeline.ask("How many leave days do employees get?")
    assert "[1]" in result["answer"]
    assert len(result["citations"]) == 1
    assert result["citations"][0]["source"] == "policy.txt"
    assert result["citations"][0]["location"] == "page=1"
    assert "[1] Source: policy.txt (page=1)" in fake_llm.last_user_prompt
    assert result["model"] == "fake-groq-model"


def test_rag_pipeline_handles_no_hits() -> None:
    """Verify empty retrieval returns a safe fallback without calling the LLM."""
    fake_llm = _FakeLLM("Should not be called")
    pipeline = RAGPipeline(ret=_FakeRetriever([]), llm=fake_llm)

    result = pipeline.ask("Unknown question?")
    assert "could not find" in result["answer"].lower()
    assert result["citations"] == []
    assert fake_llm.last_user_prompt == ""
