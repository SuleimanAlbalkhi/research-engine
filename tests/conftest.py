"""Shared fakes: a scripted LLM and a scripted search tool.

Nodes resolve their backends through ``core.nodes.get_llm`` / ``core.nodes.get_search_tool``,
so patching those two names keeps every test offline and deterministic.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from typing import Any

import pytest

from schemas.output_schemas import (
    EvaluatorOutput,
    ReportSection,
    SearchQueriesOutput,
    SourceDocument,
    SynthesizerOutput,
)


class FakeStructuredLLM:
    def __init__(self, parent: FakeLLM, schema: type) -> None:
        self._parent = parent
        self._schema = schema

    def invoke(self, messages: list) -> Any:
        self._parent.calls.append((self._schema, messages))
        responder = self._parent.responders[self._schema]
        return responder(messages)


class FakeLLM:
    """Stand-in for BaseChatModel: returns pre-built schema instances per output schema."""

    def __init__(self, responders: dict[type, Callable[[list], Any]]) -> None:
        self.responders = responders
        self.calls: list[tuple[type, list]] = []

    def with_structured_output(self, schema: type) -> FakeStructuredLLM:
        return FakeStructuredLLM(self, schema)

    def calls_for(self, schema: type) -> list[list]:
        return [msgs for s, msgs in self.calls if s is schema]


def url_for(query: str) -> str:
    return "https://example.com/" + re.sub(r"\W+", "-", query.lower()).strip("-")


class FakeSearchTool:
    """Stand-in for BaseTool, shaped like DuckDuckGoSearchResults(output_format="list").

    By default every query returns one hit with a URL derived from the query.
    ``urls`` overrides the URLs per query; queries in ``failing`` raise.
    """

    def __init__(self, failing: set[str] | None = None) -> None:
        self.failing = failing or set()
        self.urls: dict[str, list[str]] = {}
        self.queries: list[str] = []
        self._lock = threading.Lock()

    def invoke(self, query: str) -> list[dict]:
        with self._lock:
            self.queries.append(query)
        if query in self.failing:
            raise ConnectionError(f"search failed for {query!r}")
        return [
            {"link": url, "title": f"Title {url}", "snippet": f"result for {query}"}
            for url in self.urls.get(query, [url_for(query)])
        ]


def make_planner_output(queries: list[str] | None = None) -> SearchQueriesOutput:
    return SearchQueriesOutput(queries=queries or ["q1", "q2"], reasoning="test")


INVENTED_URL = "https://invented.example/not-retrieved"
URL_IN_PROMPT = re.compile(r"URL: (https?://\S+)")


def make_synth_output(messages: list | None = None) -> SynthesizerOutput:
    """Cites every URL listed in the prompt twice, plus one URL that was never retrieved,
    so tests can check that the synthesizer de-duplicates and drops unknown URLs."""
    prompt_urls = URL_IN_PROMPT.findall(messages[-1].content) if messages else []
    cited = prompt_urls + prompt_urls + [INVENTED_URL]
    return SynthesizerOutput(
        sections=[ReportSection(title="Section A", content="Body A", source_urls=cited)],
        key_findings=["finding 1", "finding 2", "finding 3"],
        sources=[
            SourceDocument(url=u, title="T", snippet="s", relevance_score=0.9) for u in cited
        ],
    )


def make_eval_output(score: float) -> EvaluatorOutput:
    return EvaluatorOutput(
        confidence_score=score,
        reasoning=f"scored {score}",
        improvement_suggestions=["add more sources"],
        knowledge_gaps=[f"gap after score {score}"],
    )


def default_queries(call: int) -> list[str]:
    """Planner/replanner call n (0-based) proposes two queries unique to that call."""
    return [f"query {call} a", f"query {call} b"]


@pytest.fixture
def fake_search(monkeypatch: pytest.MonkeyPatch) -> FakeSearchTool:
    tool = FakeSearchTool()
    monkeypatch.setattr("core.nodes.get_search_tool", lambda: tool)
    return tool


@pytest.fixture
def install_llm(monkeypatch: pytest.MonkeyPatch) -> Callable[..., FakeLLM]:
    """Install a FakeLLM.

    The evaluator returns ``scores`` in order (the last one repeats). Planner and
    replanner share the SearchQueriesOutput schema; call n returns ``queries(n)``.
    """

    def _install(
        scores: list[float], queries: Callable[[int], list[str]] = default_queries
    ) -> FakeLLM:
        remaining = list(scores)
        planner_calls = [0]

        def _plan(_messages: list) -> SearchQueriesOutput:
            call = planner_calls[0]
            planner_calls[0] += 1
            return make_planner_output(queries(call))

        def _evaluate(_messages: list) -> EvaluatorOutput:
            score = remaining.pop(0) if len(remaining) > 1 else remaining[0]
            return make_eval_output(score)

        llm = FakeLLM(
            {
                SearchQueriesOutput: _plan,
                SynthesizerOutput: make_synth_output,
                EvaluatorOutput: _evaluate,
            }
        )
        monkeypatch.setattr("core.nodes.get_llm", lambda: llm)
        return llm

    return _install
