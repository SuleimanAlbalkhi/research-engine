"""Shared fakes: a scripted LLM and a scripted search tool.

Nodes resolve their backends through ``core.nodes.get_llm`` / ``core.nodes.get_search_tool``,
so patching those two names keeps every test offline and deterministic.
"""

from __future__ import annotations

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


class FakeSearchTool:
    """Stand-in for BaseTool: returns a deterministic string, or raises for listed queries."""

    def __init__(self, failing: set[str] | None = None) -> None:
        self.failing = failing or set()
        self.queries: list[str] = []
        self._lock = threading.Lock()

    def invoke(self, query: str) -> str:
        with self._lock:
            self.queries.append(query)
        if query in self.failing:
            raise ConnectionError(f"search failed for {query!r}")
        return f"result for {query}"


def make_planner_output(queries: list[str] | None = None) -> SearchQueriesOutput:
    return SearchQueriesOutput(queries=queries or ["q1", "q2"], reasoning="test")


def make_synth_output() -> SynthesizerOutput:
    return SynthesizerOutput(
        sections=[
            ReportSection(title="Section A", content="Body A", source_urls=["https://a.example"])
        ],
        key_findings=["finding 1", "finding 2", "finding 3"],
        sources=[
            SourceDocument(
                url="https://a.example", title="A", snippet="snippet", relevance_score=0.9
            )
        ],
    )


def make_eval_output(score: float) -> EvaluatorOutput:
    return EvaluatorOutput(
        confidence_score=score,
        reasoning=f"scored {score}",
        improvement_suggestions=["add more sources"],
    )


@pytest.fixture
def fake_search(monkeypatch: pytest.MonkeyPatch) -> FakeSearchTool:
    tool = FakeSearchTool()
    monkeypatch.setattr("core.nodes.get_search_tool", lambda: tool)
    return tool


@pytest.fixture
def install_llm(monkeypatch: pytest.MonkeyPatch) -> Callable[..., FakeLLM]:
    """Install a FakeLLM whose evaluator returns the given scores in order (last one repeats)."""

    def _install(scores: list[float]) -> FakeLLM:
        remaining = list(scores)

        def _evaluate(_messages: list) -> EvaluatorOutput:
            score = remaining.pop(0) if len(remaining) > 1 else remaining[0]
            return make_eval_output(score)

        llm = FakeLLM(
            {
                SearchQueriesOutput: lambda _m: make_planner_output(),
                SynthesizerOutput: lambda _m: make_synth_output(),
                EvaluatorOutput: _evaluate,
            }
        )
        monkeypatch.setattr("core.nodes.get_llm", lambda: llm)
        return llm

    return _install
