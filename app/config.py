"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings mapped from .env or environment variables."""

    app_name: str = "Enterprise GenAI Knowledge Assistant"
    app_env: str = "development"
    log_level: str = "INFO"

    llm_provider: str = "groq"
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    ollama_model: str = "llama3.2"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chroma_dir: str = "data/chroma"

    top_k: int = 5
    chunk_size: int = 800
    chunk_overlap: int = 120
    prompt_version: str = "v1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
