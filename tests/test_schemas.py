"""The Pydantic schemas are the contract with the LLM: malformed outputs must be rejected."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from schemas.output_schemas import (
    EvaluatorOutput,
    SearchQueriesOutput,
    SourceDocument,
    SynthesizerOutput,
)

SECTION = {"title": "T", "content": "C"}


@pytest.mark.parametrize(
    "payload",
    [
        {"queries": [], "reasoning": "r"},  # empty list
        {"queries": ["ok", "   "], "reasoning": "r"},  # blank query
        {"queries": ["ok"]},  # missing reasoning
        {"queries": "not a list", "reasoning": "r"},
    ],
)
def test_search_queries_rejects_invalid(payload: dict) -> None:
    with pytest.raises(ValidationError):
        SearchQueriesOutput.model_validate(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"confidence_score": 1.5, "reasoning": "r"},
        {"confidence_score": -0.1, "reasoning": "r"},
        {"confidence_score": "high", "reasoning": "r"},
        {"reasoning": "r"},  # missing score
        {"confidence_score": 0.5},  # missing reasoning
        {"confidence_score": 0.5, "reasoning": "r", "knowledge_gaps": "not a list"},
    ],
)
def test_evaluator_rejects_invalid(payload: dict) -> None:
    with pytest.raises(ValidationError):
        EvaluatorOutput.model_validate(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"sections": [], "key_findings": ["a", "b", "c"]},  # no sections
        {"sections": [SECTION], "key_findings": ["a", "b"]},  # too few findings
        {"sections": [SECTION], "key_findings": list("abcdef")},  # too many findings
        {"sections": [{"title": "T"}], "key_findings": ["a", "b", "c"]},  # section w/o content
    ],
)
def test_synthesizer_rejects_invalid(payload: dict) -> None:
    with pytest.raises(ValidationError):
        SynthesizerOutput.model_validate(payload)


@pytest.mark.parametrize("score", [-0.01, 1.01])
def test_source_relevance_score_bounds(score: float) -> None:
    with pytest.raises(ValidationError):
        SourceDocument(url="u", title="t", snippet="s", relevance_score=score)


def test_evaluator_rejects_malformed_json() -> None:
    with pytest.raises(ValidationError):
        EvaluatorOutput.model_validate_json('{"confidence_score": 0.9, "reasoning": ')


def test_valid_outputs_are_accepted() -> None:
    SearchQueriesOutput(queries=["q"], reasoning="r")
    EvaluatorOutput(confidence_score=0.0, reasoning="r")
    EvaluatorOutput(confidence_score=1.0, reasoning="r")
    out = SynthesizerOutput(sections=[SECTION], key_findings=["a", "b", "c"])
    assert out.sources == []


def test_knowledge_gaps_default_empty_blanks_dropped_and_capped() -> None:
    assert EvaluatorOutput(confidence_score=0.5, reasoning="r").knowledge_gaps == []
    out = EvaluatorOutput(
        confidence_score=0.5, reasoning="r", knowledge_gaps=[" ", "g1", "g2 ", *"abcdef"]
    )
    assert out.knowledge_gaps == ["g1", "g2", "a", "b", "c"]
