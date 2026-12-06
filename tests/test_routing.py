"""Unit tests for the conditional edge after the evaluator."""

from __future__ import annotations

import pytest

from core.constants import MAX_LOOP_COUNT, MIN_CONFIDENCE_SCORE
from core.graph import _route_after_evaluator

LOW = MIN_CONFIDENCE_SCORE - 0.01


def test_low_score_below_loop_cap_routes_back_to_researcher() -> None:
    state = {"confidence_score": LOW, "loop_count": 1}
    assert _route_after_evaluator(state) == "researcher"


def test_score_at_threshold_finalizes() -> None:
    state = {"confidence_score": MIN_CONFIDENCE_SCORE, "loop_count": 1}
    assert _route_after_evaluator(state) == "finalizer"


@pytest.mark.parametrize("loops", [MAX_LOOP_COUNT, MAX_LOOP_COUNT + 1])
def test_low_score_at_loop_cap_finalizes(loops: int) -> None:
    state = {"confidence_score": LOW, "loop_count": loops}
    assert _route_after_evaluator(state) == "finalizer"


def test_missing_score_defaults_to_retry() -> None:
    # confidence_score defaults to 0.0 and loop_count to 0 when absent.
    assert _route_after_evaluator({}) == "researcher"
