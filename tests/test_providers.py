"""Provider factories, exercised without network access."""

from __future__ import annotations

import pytest

from core.config import get_settings
from core.nodes import researcher_node
from core.providers import get_llm, get_search_tool, normalize_search_results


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



def test_ollama_num_gpu_reaches_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_NUM_GPU", "20")

    llm = get_llm()

    assert llm.num_gpu == 20
    # The value ends up in the options sent with each Ollama chat request.
    assert llm._chat_params([])["options"]["num_gpu"] == 20


def test_ollama_num_gpu_unset_leaves_choice_to_ollama(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here, so only defaults apply
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("OLLAMA_NUM_GPU", raising=False)

    llm = get_llm()

    assert llm.num_gpu is None
    assert "num_gpu" not in (llm._chat_params([]).get("options") or {})


def test_duckduckgo_factory_returns_list_output(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from langchain_community.tools import DuckDuckGoSearchResults

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SEARCH_PROVIDER", "duckduckgo")

    tool = get_search_tool()

    assert isinstance(tool, DuckDuckGoSearchResults)
    assert tool.output_format == "list"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (  # DuckDuckGoSearchResults(output_format="list")
            [{"link": "https://d.example", "title": "D", "snippet": "s"}],
            [{"url": "https://d.example", "title": "D", "content": "s"}],
        ),
        (  # TavilySearch
            FAKE_RESPONSE,
            [{"url": "https://t.example", "title": "T", "content": "snippet"}],
        ),
        ("plain text", [{"url": None, "title": "", "content": "plain text"}]),
        ("   ", []),
        ([{"title": "empty"}, "junk"], []),
        (None, []),
    ],
)
def test_normalize_search_results(raw, expected) -> None:
    assert normalize_search_results(raw) == expected
