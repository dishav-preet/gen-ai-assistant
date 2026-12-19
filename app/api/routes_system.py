"""System endpoints for health checks, service status, and metrics."""

import json
import math
from typing import Any

from fastapi import APIRouter

from app.config import settings
from app.observability.logger import LOG_FILE

router = APIRouter(tags=["system"])


def _percentile(values: list[float], pct: float) -> float:
    """Compute a simple nearest-rank percentile."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1)
    return round(sorted_vals[idx], 1)


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status and metadata."""
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "env": settings.app_env,
        "model": settings.groq_model,
    }


@router.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Return aggregate RAG metrics computed from the JSONL event log."""
    if not LOG_FILE.exists():
        return {
            "total_requests": 0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "avg_retrieve_ms": 0.0,
            "avg_generate_ms": 0.0,
            "status_counts": {},
        }

    latencies: list[float] = []
    ret_times: list[float] = []
    gen_times: list[float] = []
    status_counts: dict[str, int] = {}
    total = 0

    for line in LOG_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue

        total += 1
        status = str(event.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1

        if "latency_ms" in event:
            latencies.append(float(event["latency_ms"]))
        if "retrieve_ms" in event:
            ret_times.append(float(event["retrieve_ms"]))
        if "generate_ms" in event:
            gen_times.append(float(event["generate_ms"]))

    return {
        "total_requests": total,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": _percentile(latencies, 95),
        "avg_retrieve_ms": round(sum(ret_times) / len(ret_times), 1) if ret_times else 0.0,
        "avg_generate_ms": round(sum(gen_times) / len(gen_times), 1) if gen_times else 0.0,
        "status_counts": status_counts,
    }