"""End-to-end runs of the compiled graph with a mocked LLM and mocked search.

Covers the human-in-the-loop interrupt/resume and the evaluate → replan → research loop.
"""

from __future__ import annotations

import uuid

from langgraph.types import Command

from core.constants import MAX_LOOP_COUNT, MIN_CONFIDENCE_SCORE
from core.graph import build_graph
from schemas.output_schemas import EvaluatorOutput, SearchQueriesOutput, SynthesizerOutput
from tests.conftest import INVENTED_URL, url_for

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


def _doc_urls(result: dict) -> list[str]:
    return [d["url"] for d in result["retrieved_docs"]]


# ── (a) the retry searches for something new ─────────────────────────────────

def test_retry_uses_new_queries_from_replanner(install_llm, fake_search) -> None:
    llm = install_llm([LOW, MIN_CONFIDENCE_SCORE])

    result = _run()

    first_pass, second_pass = fake_search.queries[:2], fake_search.queries[2:]
    assert set(first_pass) == {"query 0 a", "query 0 b"}
    assert set(second_pass) == {"query 1 a", "query 1 b"}
    assert not set(first_pass) & set(second_pass)
    assert len(llm.calls_for(EvaluatorOutput)) == 2
    assert result["loop_count"] == 2
    assert sorted(result["used_queries"]) == sorted(first_pass + second_pass)


def test_replanner_drops_already_used_queries(install_llm, fake_search) -> None:
    def queries(call: int) -> list[str]:
        if call == 0:
            return ["alpha", "beta"]
        # repeats (different case/whitespace), an in-batch duplicate, and one new query
        return ["  ALPHA ", "beta", "gamma", "Gamma"]

    install_llm([LOW, MIN_CONFIDENCE_SCORE], queries=queries)

    _run()

    assert sorted(fake_search.queries[:2]) == ["alpha", "beta"]
    assert fake_search.queries[2:] == ["gamma"]


def test_replanner_prompt_contains_gaps_and_used_queries(install_llm, fake_search) -> None:
    llm = install_llm([LOW, MIN_CONFIDENCE_SCORE])

    _run(["alpha"])

    replanner_prompt = llm.calls_for(SearchQueriesOutput)[1][-1].content
    assert f"gap after score {LOW}" in replanner_prompt
    assert "- alpha" in replanner_prompt


def test_no_new_queries_finalizes_without_searching_again(install_llm, fake_search) -> None:
    install_llm([LOW], queries=lambda call: ["alpha"])  # replanner only repeats itself

    result = _run(["alpha"])

    assert fake_search.queries == ["alpha"]
    assert result["loop_count"] == 1
    assert "final_report" in result


# ── (b) duplicate URLs do not reach the report again ─────────────────────────

def test_duplicate_urls_are_not_added_again(install_llm, fake_search) -> None:
    shared, first_only, new = (
        "https://shared.example/page",
        "https://first.example/page",
        "https://new.example/page",
    )
    fake_search.urls = {
        "query 0 a": [shared, first_only],
        # second pass finds the same URLs again (one with a trailing slash and fragment)
        "query 1 a": [shared + "/", new],
        "query 1 b": [first_only + "#section"],
    }
    install_llm([LOW, MIN_CONFIDENCE_SCORE])

    result = _run()

    urls = _doc_urls(result)
    assert sorted(urls) == sorted([shared, first_only, url_for("query 0 b"), new])

    source_urls = [s["url"] for s in result["sources"]]
    assert len(source_urls) == len(set(source_urls))
    assert sorted(source_urls) == sorted(urls)

    report = result["final_report"]
    assert report.count(shared) == 1
    assert report.count(first_only) == 1
    assert INVENTED_URL not in report
    assert INVENTED_URL not in source_urls


# ── (c) the loop still stops at MAX_LOOP_COUNT ───────────────────────────────

def test_loop_stops_at_max_loop_count(install_llm, fake_search) -> None:
    llm = install_llm([0.0])  # never good enough

    result = _run()

    assert result["loop_count"] == MAX_LOOP_COUNT
    assert len(llm.calls_for(EvaluatorOutput)) == MAX_LOOP_COUNT
    # one planner call + one replanner call per retry
    assert len(llm.calls_for(SearchQueriesOutput)) == MAX_LOOP_COUNT
    assert len(fake_search.queries) == 2 * MAX_LOOP_COUNT
    assert len(set(fake_search.queries)) == 2 * MAX_LOOP_COUNT
    assert f"Loops: {MAX_LOOP_COUNT}" in result["final_report"]


# ── unchanged behaviour ──────────────────────────────────────────────────────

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


def test_high_score_finalizes_after_one_pass(install_llm, fake_search) -> None:
    llm = install_llm([1.0])

    result = _run(["alpha"])

    assert result["loop_count"] == 1
    assert len(llm.calls_for(EvaluatorOutput)) == 1
    assert len(llm.calls_for(SearchQueriesOutput)) == 1  # replanner never runs
    assert result["final_report"].startswith("# test topic")


def test_resume_without_queries_falls_back_to_planner_output(install_llm, fake_search) -> None:
    install_llm([1.0])
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    graph.invoke(INPUTS, config)
    # Note: an empty dict is falsy and LangGraph does not treat it as a resume value,
    # so the payload must be non-empty to reach the fallback branch.
    result = graph.invoke(Command(resume={"approved": True}), config)

    assert result["validated_search_queries"] == ["query 0 a", "query 0 b"]
