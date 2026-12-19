"""Chat endpoint powered by the RAG pipeline."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from groq import APIConnectionError, APIError, APITimeoutError, RateLimitError
from pydantic import BaseModel, Field

from app.rag.pipeline import rag_pipeline

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    """Request payload for asking a question."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


@router.post("")
def chat(request: ChatRequest, http_request: Request) -> dict[str, Any]:
    """Answer a user question using retrieved documents and Groq LLM."""
    try:
        request_id = getattr(http_request.state, "request_id", None)
        return rag_pipeline.ask(
            question=request.question,
            top_k=request.top_k,
            request_id=request_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Configuration error: {exc}",
        ) from exc
    except RateLimitError as exc:
        raise HTTPException(
            status_code=503,
            detail="The LLM provider is currently rate-limited. Please retry shortly.",
        ) from exc
    except (APITimeoutError, APIConnectionError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not reach the LLM provider. Please try again in a moment.",
        ) from exc
    except APIError as exc:
        raise HTTPException(
            status_code=503,
            detail="The LLM provider returned an unexpected error. Please try again later.",
        ) from exc