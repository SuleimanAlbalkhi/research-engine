from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # LLM
    llm_provider: Literal["ollama", "openai"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:4b-q4_K_M"
    # Layers offloaded to GPU. None = let Ollama decide; 0 = CPU only.
    ollama_num_gpu: int | None = None
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    # Search
    search_provider: Literal["duckduckgo", "tavily"] = "duckduckgo"
    tavily_api_key: str | None = None

    # LangSmith Tracing (optional)
    langsmith_api_key: str | None = None
    langchain_tracing_v2: bool = False
    langchain_project: str = "research-engine"

    @model_validator(mode="after")
    def validate_api_keys(self) -> Settings:
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ValueError(
                "llm_provider='openai' requires OPENAI_API_KEY in .env"
            )
        if self.search_provider == "tavily" and not self.tavily_api_key:
            raise ValueError(
                "search_provider='tavily' requires TAVILY_API_KEY in .env"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton – call get_settings.cache_clear() in tests after env changes."""
    return Settings()


def configure_tracing(settings: Settings | None = None) -> bool:
    """Export the LangSmith settings to os.environ, where LangChain reads them.

    pydantic-settings loads .env into the Settings object only, not into the
    process environment. Tracing is opt-in: it is enabled only when
    LANGCHAIN_TRACING_V2 is true *and* LANGSMITH_API_KEY is set. In every other
    case the tracing flags are written as "false", so nothing is sent to
    LangSmith even if the shell environment says otherwise.

    Returns whether tracing is enabled.
    """
    settings = settings or get_settings()
    enabled = settings.langchain_tracing_v2 and bool(settings.langsmith_api_key)

    if settings.langchain_tracing_v2 and not settings.langsmith_api_key:
        logger.warning(
            "LANGCHAIN_TRACING_V2 is true but LANGSMITH_API_KEY is missing; tracing stays off."
        )

    flag = "true" if enabled else "false"
    # LANGSMITH_* takes precedence over LANGCHAIN_* in langsmith, so set both.
    os.environ["LANGSMITH_TRACING_V2"] = flag
    os.environ["LANGCHAIN_TRACING_V2"] = flag
    if enabled:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = settings.langchain_project
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
        logger.info("LangSmith tracing enabled (project '%s').", settings.langchain_project)

    # langsmith caches environment lookups; drop the cache so the values above apply.
    try:
        from langsmith.utils import get_env_var
    except ImportError:  # langsmith is a transitive dependency; tolerate its absence
        pass
    else:
        get_env_var.cache_clear()

    return enabled
