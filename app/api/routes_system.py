"""System endpoints for health checks and service status."""

from fastapi import APIRouter

from app.config import settings

router = APIRouter(tags=["system"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status and metadata."""
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "env": settings.app_env,
        "llm_provider": settings.llm_provider,
    }
