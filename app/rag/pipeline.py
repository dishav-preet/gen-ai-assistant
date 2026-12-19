"""End-to-end RAG pipeline with guardrails, citations, and observability logging."""

import re
import time
from typing import Any

from app.config import settings
from app.guardrails.safety import (
    has_sufficient_relevance,
    is_prompt_injection,
    redact_pii,
    validate_citations,
)
from app.observability.logger import log_rag_event
from app.rag.llm.groq_client import GroqClient, groq_client as default_llm
from app.rag.prompts import get_system_prompt
from app.rag.retriever import Retriever, retriever as default_retriever

_CITATION_RE = re.compile(r"\[(\d+)\]")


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
    """Orchestrates guarded retrieval, LLM generation, and query telemetry."""

    def __init__(
        self,
        ret: Retriever | None = None,
        llm: GroqClient | None = None,
        enable_logging: bool = True,
    ) -> None:
        self.retriever = ret or default_retriever
        self.llm = llm or default_llm
        self.enable_logging = enable_logging

    def _record(
        self,
        question: str,
        start: float,
        num_hits: int,
        top_score: float,
        status: str,
        retrieve_ms: float = 0.0,
        generate_ms: float = 0.0,
        request_id: str | None = None,
        guardrails: dict[str, Any] | None = None,
    ) -> None:
        if not self.enable_logging:
            return
        latency_ms = (time.perf_counter() - start) * 1000
        log_rag_event(
            question=question,
            model=self.llm.model,
            prompt_version=settings.prompt_version,
            latency_ms=latency_ms,
            num_hits=num_hits,
            top_score=top_score,
            status=status,
            retrieve_ms=retrieve_ms,
            generate_ms=generate_ms,
            request_id=request_id,
            guardrails=guardrails,
        )

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve relevant context and generate a cited, guarded answer."""
        start = time.perf_counter()
        if is_prompt_injection(question):
            self._record(
                question,
                start,
                num_hits=0,
                top_score=0.0,
                status="blocked",
                request_id=request_id,
                guardrails={"injection_blocked": True},
            )
            return {
                "answer": "I cannot process that request because it appears to override system instructions.",
                "citations": [],
                "prompt_version": settings.prompt_version,
                "model": self.llm.model,
            }

        t_ret = time.perf_counter()
        hits = self.retriever.retrieve(question, top_k=top_k)
        retrieve_ms = (time.perf_counter() - t_ret) * 1000
        top_score = max((float(h.get("score", 0.0)) for h in hits), default=0.0)

        if not has_sufficient_relevance(hits):
            self._record(
                question,
                start,
                num_hits=len(hits),
                top_score=top_score,
                status="low_relevance",
                retrieve_ms=retrieve_ms,
                request_id=request_id,
                guardrails={"low_relevance": True},
            )
            return {
                "answer": "I could not find relevant enough information in your documents to answer that question.",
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
        system_prompt = get_system_prompt(settings.prompt_version)

        t_gen = time.perf_counter()
        raw_answer = self.llm.generate(system_prompt=system_prompt, user_prompt=user_prompt)
        generate_ms = (time.perf_counter() - t_gen) * 1000

        redacted = redact_pii(raw_answer)
        redacted = re.sub(r"【(\d+)】", r"[\1]", redacted)
        safe_answer, invalid_cites = validate_citations(redacted, len(citations))

        # Return only the sources the answer actually cites.
        used_ids = {int(n) for n in _CITATION_RE.findall(safe_answer)}
        cited_only = [c for c in citations if c["id"] in used_ids]

        self._record(
            question,
            start,
            num_hits=len(hits),
            top_score=top_score,
            status="ok",
            retrieve_ms=retrieve_ms,
            generate_ms=generate_ms,
            request_id=request_id,
            guardrails={
                "pii_redacted": redacted != raw_answer,
                "invalid_citations": invalid_cites,
                "cited_sources": len(cited_only),
            },
        )
        return {
            "answer": safe_answer,
            "citations": cited_only,
            "prompt_version": settings.prompt_version,
            "model": self.llm.model,
        }


rag_pipeline = RAGPipeline()