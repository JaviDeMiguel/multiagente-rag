"""Configuración de la aplicación (variables de entorno / .env)."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["anthropic", "openai", "fake"]


class Settings(BaseSettings):
    """Ajustes globales.

    El proveedor por defecto es `fake`: así el proyecto arranca, se demuestra y
    se testea **sin claves ni coste**. Cambia `LLM_PROVIDER` a `anthropic` u
    `openai` (con su API key) para usar modelos reales.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Proveedor de LLM ---
    llm_provider: Provider = "fake"
    llm_temperature: float = 0.0
    max_tokens: int = 1024

    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-opus-4-8"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o"

    # --- RAG ---
    embedding_dim: int = 512
    top_k: int = 4
    chunk_size: int = 120
    chunk_overlap: int = 30
    corpus_dir: str = "data/corpus"

    # --- Agentes ---
    max_retries: int = 2  # reintentos del bucle synthesizer↔critic

    # --- Guardrails ---
    min_question_len: int = 4
    max_question_len: int = 2000


@lru_cache
def get_settings() -> Settings:
    """Devuelve una instancia cacheada de la configuración."""
    return Settings()
