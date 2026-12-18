"""Chat endpoint powered by the RAG pipeline."""

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.rag.pipeline import rag_pipeline

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    """Request payload for asking a question."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


@router.post("")
def chat(request: ChatRequest) -> dict[str, Any]:
    """Answer a user question using retrieved documents and Groq LLM."""
    try:
        return rag_pipeline.ask(question=request.question, top_k=request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
