"""FastAPI application entrypoint."""

from fastapi import FastAPI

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
