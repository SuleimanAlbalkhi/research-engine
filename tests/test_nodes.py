"""Unit tests for individual nodes and helpers that need no graph."""

from __future__ import annotations

import pytest

from core.constants import MAX_LOOP_COUNT
from core.nodes import (
    _filter_new_queries,
    _queries_for_depth,
    evaluator_node,
    finalizer_node,
    researcher_node,
)


@pytest.mark.parametrize(
    ("depth", "expected"), [(1, 2), (2, 3), (3, 5), (4, 7), (5, 10), (99, 5)]
)
def test_queries_for_depth(depth: int, expected: int) -> None:
    assert _queries_for_depth(depth) == expected


def test_researcher_isolates_single_query_failure(fake_search) -> None:
    fake_search.failing = {"bad"}

    out = researcher_node({"validated_search_queries": ["good", "bad"]})

    assert [d["query"] for d in out["retrieved_docs"]] == ["good"]


def test_researcher_raises_when_every_query_fails(fake_search) -> None:
    fake_search.failing = {"a", "b"}

    with pytest.raises(RuntimeError, match="All 2 queries failed"):
        researcher_node({"validated_search_queries": ["a", "b"]})


def test_evaluator_guard_forces_finalization_past_cap(install_llm) -> None:
    llm = install_llm([0.0])

    out = evaluator_node({"loop_count": MAX_LOOP_COUNT})

    assert out["loop_count"] == MAX_LOOP_COUNT + 1
    assert llm.calls == []  # guard returns before calling the LLM


def test_finalizer_appends_metadata() -> None:
    out = finalizer_node(
        {"draft": "# Draft", "confidence_score": 0.8, "loop_count": 2, "sources": [{}, {}]}
    )
    assert out["final_report"].startswith("# Draft")
    assert "Confidence Score: 0.80 | Loops: 2 | Sources: 2" in out["final_report"]


def test_researcher_skips_urls_already_in_state(fake_search) -> None:
    fake_search.urls = {"q": ["https://known.example/a/", "https://fresh.example"]}
    state = {
        "validated_search_queries": ["q"],
        "retrieved_docs": [{"query": "old", "url": "https://known.example/a", "content": "x"}],
    }

    out = researcher_node(state)

    assert [d["url"] for d in out["retrieved_docs"]] == ["https://fresh.example"]
    assert out["used_queries"] == ["q"]


def test_researcher_counts_no_results_as_failure(fake_search) -> None:
    fake_search.urls = {"q": []}

    with pytest.raises(RuntimeError, match="All 1 queries failed"):
        researcher_node({"validated_search_queries": ["q"]})


def test_filter_new_queries_ignores_case_whitespace_and_batch_repeats() -> None:
    assert _filter_new_queries(
        ["Old  Query", "new one", "NEW ONE", " ", "other"], used=["old query"]
    ) == ["new one", "other"]
