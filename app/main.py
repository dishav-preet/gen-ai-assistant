"""FastAPI application entrypoint."""

from fastapi import FastAPI
import json
from pathlib import Path
import uuid
from fastapi import Request
from app.api.routes_chat import router as chat_router
from app.api.routes_documents import router as documents_router
from app.api.routes_system import router as system_router
from app.config import settings


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(title=settings.app_name)
    application.include_router(system_router)
    application.include_router(documents_router)
    application.include_router(chat_router)
    return application


app = create_app()

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/metrics")
def get_metrics():
    """Return aggregate RAG metrics computed from data/logs/rag_events.jsonl."""
    log_path = Path("data/logs/rag_events.jsonl")
    if not log_path.exists():
        return {
            "total_requests": 0,
            "avg_latency_ms": 0.0,
            "avg_retrieve_ms": 0.0,
            "avg_generate_ms": 0.0,
        }

    latencies, ret_times, gen_times = [], [], []
    total = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        total += 1
        if "latency_ms" in event:
            latencies.append(float(event["latency_ms"]))
        if "retrieve_ms" in event:
            ret_times.append(float(event["retrieve_ms"]))
        if "generate_ms" in event:
            gen_times.append(float(event["generate_ms"]))

    return {
        "total_requests": total,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "avg_retrieve_ms": round(sum(ret_times) / len(ret_times), 1) if ret_times else 0.0,
        "avg_generate_ms": round(sum(gen_times) / len(gen_times), 1) if gen_times else 0.0,
    }
