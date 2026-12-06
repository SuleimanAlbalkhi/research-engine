"""Provider factories, exercised without network access."""

from __future__ import annotations

import pytest

from core.config import get_settings
from core.nodes import researcher_node
from core.providers import get_llm, get_search_tool


@pytest.fixture(autouse=True)
def _clear_caches():
    get_settings.cache_clear()
    get_llm.cache_clear()
    get_search_tool.cache_clear()
    yield
    get_settings.cache_clear()
    get_llm.cache_clear()
    get_search_tool.cache_clear()


@pytest.fixture
def tavily_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-not-a-real-key")


FAKE_RESPONSE = {
    "query": "q",
    "results": [
        {"title": "T", "url": "https://t.example", "content": "snippet", "score": 0.9}
    ],
    "response_time": 0.01,
}


def test_tavily_factory_returns_current_tool_class(tavily_env) -> None:
    from langchain_tavily import TavilySearch

    tool = get_search_tool()

    assert isinstance(tool, TavilySearch)
    assert tool.max_results == 5
    assert tool.api_wrapper.tavily_api_key.get_secret_value() == "tvly-test-not-a-real-key"


def test_tavily_tool_invokes_mocked_client(tavily_env, monkeypatch: pytest.MonkeyPatch) -> None:
    from langchain_tavily._utilities import TavilySearchAPIWrapper

    seen: dict = {}

    def fake_raw_results(self, **kwargs):
        seen.update(kwargs)
        return FAKE_RESPONSE

    monkeypatch.setattr(TavilySearchAPIWrapper, "raw_results", fake_raw_results)

    result = get_search_tool().invoke("q")

    assert seen["query"] == "q"
    assert seen["max_results"] == 5
    assert result["results"][0]["url"] == "https://t.example"


def test_tavily_api_error_counts_as_failed_query(
    tavily_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langchain_tavily._utilities import TavilySearchAPIWrapper

    def failing_raw_results(self, **kwargs):
        raise ConnectionError("unauthorized")

    monkeypatch.setattr(TavilySearchAPIWrapper, "raw_results", failing_raw_results)
    monkeypatch.setattr("core.nodes.get_search_tool", get_search_tool)

    # TavilySearch returns {"error": ...} instead of raising; the researcher must not
    # count that as a successful document.
    with pytest.raises(RuntimeError, match="All 1 queries failed"):
        researcher_node({"validated_search_queries": ["q"]})
