"""Unit tests for the conditional edge after the evaluator."""

from __future__ import annotations

import pytest

from core.constants import MAX_LOOP_COUNT, MIN_CONFIDENCE_SCORE
from core.graph import _route_after_evaluator, _route_after_replanner

LOW = MIN_CONFIDENCE_SCORE - 0.01


def test_low_score_below_loop_cap_routes_to_replanner() -> None:
    state = {"confidence_score": LOW, "loop_count": 1}
    assert _route_after_evaluator(state) == "replanner"


def test_score_at_threshold_finalizes() -> None:
    state = {"confidence_score": MIN_CONFIDENCE_SCORE, "loop_count": 1}
    assert _route_after_evaluator(state) == "finalizer"


@pytest.mark.parametrize("loops", [MAX_LOOP_COUNT, MAX_LOOP_COUNT + 1])
def test_low_score_at_loop_cap_finalizes(loops: int) -> None:
    state = {"confidence_score": LOW, "loop_count": loops}
    assert _route_after_evaluator(state) == "finalizer"


def test_missing_score_defaults_to_retry() -> None:
    # confidence_score defaults to 0.0 and loop_count to 0 when absent.
    assert _route_after_evaluator({}) == "replanner"


def test_replanner_with_new_queries_routes_to_researcher() -> None:
    assert _route_after_replanner({"validated_search_queries": ["new"]}) == "researcher"


def test_replanner_without_new_queries_finalizes() -> None:
    assert _route_after_replanner({"validated_search_queries": []}) == "finalizer"
