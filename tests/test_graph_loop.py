"""End-to-end runs of the compiled graph with a mocked LLM and mocked search.

Covers the human-in-the-loop interrupt/resume and the evaluate → retry loop.
"""

from __future__ import annotations

import uuid

from langgraph.types import Command

from core.constants import MAX_LOOP_COUNT, MIN_CONFIDENCE_SCORE
from core.graph import build_graph
from schemas.output_schemas import EvaluatorOutput, SynthesizerOutput

LOW = MIN_CONFIDENCE_SCORE - 0.01
INPUTS = {
    "topic": "test topic",
    "persona": "engineer",
    "search_depth": 1,
    "output_format": "markdown report",
}


def _run(queries: list[str] | None = None) -> dict:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused = graph.invoke(INPUTS, config)
    assert "__interrupt__" in paused, "graph should pause at human_review"
    assert "final_report" not in paused

    resume_queries = queries if queries is not None else paused["search_queries"]
    return graph.invoke(Command(resume={"validated_search_queries": resume_queries}), config)


def test_low_score_triggers_researcher_again(install_llm, fake_search) -> None:
    llm = install_llm([LOW, MIN_CONFIDENCE_SCORE])

    result = _run(["alpha", "beta"])

    # Two researcher passes over the two validated queries.
    assert sorted(fake_search.queries) == ["alpha", "alpha", "beta", "beta"]
    assert len(llm.calls_for(EvaluatorOutput)) == 2
    assert result["loop_count"] == 2
    assert result["confidence_score"] == MIN_CONFIDENCE_SCORE
    # Reducer: documents from both passes are kept.
    assert len(result["retrieved_docs"]) == 4


def test_retry_synthesis_receives_evaluator_feedback(install_llm, fake_search) -> None:
    llm = install_llm([LOW, MIN_CONFIDENCE_SCORE])

    _run(["alpha"])

    synth_calls = llm.calls_for(SynthesizerOutput)
    assert len(synth_calls) == 2
    first_prompt = synth_calls[0][-1].content
    retry_prompt = synth_calls[1][-1].content
    assert "Improvement Request" not in first_prompt
    assert "Improvement Request" in retry_prompt
    assert f"scored {LOW}" in retry_prompt


def test_loop_stops_at_max_loop_count(install_llm, fake_search) -> None:
    llm = install_llm([0.0])  # never good enough

    result = _run(["alpha"])

    assert result["loop_count"] == MAX_LOOP_COUNT
    assert len(llm.calls_for(EvaluatorOutput)) == MAX_LOOP_COUNT
    assert len(fake_search.queries) == MAX_LOOP_COUNT
    assert "final_report" in result
    assert f"Loops: {MAX_LOOP_COUNT}" in result["final_report"]


def test_high_score_finalizes_after_one_pass(install_llm, fake_search) -> None:
    llm = install_llm([1.0])

    result = _run(["alpha"])

    assert result["loop_count"] == 1
    assert len(llm.calls_for(EvaluatorOutput)) == 1
    assert result["final_report"].startswith("# test topic")


def test_resume_without_queries_falls_back_to_planner_output(install_llm, fake_search) -> None:
    install_llm([1.0])
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    graph.invoke(INPUTS, config)
    # Note: an empty dict is falsy and LangGraph does not treat it as a resume value,
    # so the payload must be non-empty to reach the fallback branch.
    result = graph.invoke(Command(resume={"approved": True}), config)

    assert result["validated_search_queries"] == ["q1", "q2"]
