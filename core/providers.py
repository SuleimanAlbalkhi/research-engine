from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from core.config import get_settings


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """Returns the configured LLM.
    Nodes import only this return type – never the concrete class."""
    settings = get_settings()

    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0.1,
            num_gpu=settings.ollama_num_gpu,
        )

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.1,
        )

    raise ValueError(f"Unknown LLM-Provider: {settings.llm_provider!r}")


@lru_cache(maxsize=1)
def get_search_tool() -> BaseTool:
    """Returns the configured Search-Tool."""
    settings = get_settings()

    if settings.search_provider == "duckduckgo":
        from langchain_community.tools import DuckDuckGoSearchResults
        # output_format="list" returns [{"title", "link", "snippet"}, ...] so URLs survive.
        return DuckDuckGoSearchResults(output_format="list", max_results=5)

    if settings.search_provider == "tavily":
        from langchain_tavily import TavilySearch
        return TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=5,
        )

    raise ValueError(f"Unknown Search-Provider: {settings.search_provider!r}")


def normalize_search_results(raw: Any) -> list[dict]:
    """Converts the raw output of any supported search tool into a list of hits.

    Each hit is {"url": str | None, "title": str, "content": str}. Supported shapes:
    DuckDuckGoSearchResults (list of {"link", "title", "snippet"}), TavilySearch
    ({"results": [{"url", "title", "content"}, ...]}) and plain strings (no URL).
    """
    if isinstance(raw, dict):
        return normalize_search_results(raw.get("results", []))

    if isinstance(raw, str):
        return [{"url": None, "title": "", "content": raw}] if raw.strip() else []

    hits: list[dict] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            url = item.get("url") or item.get("link") or item.get("href")
            content = item.get("content") or item.get("snippet") or item.get("body") or ""
            if not url and not content:
                continue
            hits.append({"url": url, "title": item.get("title", ""), "content": content})
    return hits
