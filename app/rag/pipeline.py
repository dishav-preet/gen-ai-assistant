"""End-to-end RAG pipeline combining retrieval, grounded prompting, and citations."""

from typing import Any

from app.config import settings
from app.rag.llm.groq_client import GroqClient, groq_client as default_llm
from app.rag.retriever import Retriever, retriever as default_retriever

SYSTEM_PROMPT = (
    "You are an Enterprise GenAI Knowledge Assistant. "
    "Answer the user's question using ONLY the provided context snippets. "
    "Cite supporting snippets inline using their bracketed number, like [1] or [2]. "
    "If the context does not contain the answer, clearly say you do not have enough "
    "information in the provided documents—do not make up facts."
)


def _format_context(hits: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Format retrieved chunks into a numbered prompt block and citation list."""
    blocks: list[str] = []
    citations: list[dict[str, Any]] = []

    for idx, hit in enumerate(hits, start=1):
        meta = hit.get("metadata", {})
        source = str(meta.get("source", "unknown"))
        location_parts: list[str] = []
        if "sheet" in meta:
            location_parts.append(f"sheet={meta['sheet']}")
        if "page" in meta:
            location_parts.append(f"page={meta['page']}")
        if "row" in meta:
            location_parts.append(f"row={meta['row']}")
        location = ", ".join(location_parts) if location_parts else "n/a"

        blocks.append(f"[{idx}] Source: {source} ({location})\n{hit['text']}")
        citations.append(
            {
                "id": idx,
                "source": source,
                "location": location,
                "chunk_id": hit.get("chunk_id", ""),
                "score": hit.get("score", 0.0),
                "excerpt": hit["text"][:200],
            }
        )

    return "\n\n".join(blocks), citations


class RAGPipeline:
    """Orchestrates semantic retrieval and grounded LLM answer generation."""

    def __init__(
        self,
        ret: Retriever | None = None,
        llm: GroqClient | None = None,
    ) -> None:
        self.retriever = ret or default_retriever
        self.llm = llm or default_llm

    def ask(self, question: str, top_k: int | None = None) -> dict[str, Any]:
        """Retrieve relevant context and generate a cited answer."""
        hits = self.retriever.retrieve(question, top_k=top_k)
        if not hits:
            return {
                "answer": "I could not find any relevant documents to answer your question.",
                "citations": [],
                "prompt_version": settings.prompt_version,
                "model": self.llm.model,
            }

        context_text, citations = _format_context(hits)
        user_prompt = (
            f"Context:\n{context_text}\n\n"
            f"Question: {question}\n\n"
            "Answer with inline citations like [1]:"
        )
        answer = self.llm.generate(system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt)

        return {
            "answer": answer,
            "citations": citations,
            "prompt_version": settings.prompt_version,
            "model": self.llm.model,
        }


rag_pipeline = RAGPipeline()
