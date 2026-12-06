from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urldefrag

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from core.constants import MAX_LOOP_COUNT, MIN_CONFIDENCE_SCORE
from core.providers import get_llm, get_search_tool, normalize_search_results
from core.state import ResearchState
from schemas.output_schemas import (
    EvaluatorOutput as EvaluationOutput,
    SearchQueriesOutput,
    SynthesizerOutput as SynthesisOutput,
)

logger = logging.getLogger(__name__)


def planner_node(state: ResearchState) -> dict:
    """
    Generates structured search queries from the user configuration.

    Reads:  topic, persona, search_depth
    Writes: search_queries
    """
    structured_llm = get_llm().with_structured_output(SearchQueriesOutput)

    query_count = _queries_for_depth(state["search_depth"])

    messages = [
        SystemMessage(content=(
            f"You are a precise research planner. "
            f"Your task is to create search queries for a {state['persona']}. "
            f"Think step by step: What do you need to know about the topic? "
            f"Which aspects are particularly relevant for a {state['persona']}?"
        )),
        HumanMessage(content=(
            f"Topic: {state['topic']}\n"
            f"Persona: {state['persona']}\n"
            f"Search Depth: {state['search_depth']}/5\n\n"
            f"Generate exactly {query_count} precise, different search queries in English. "
            f"Every query must cover a different aspect of the topic."
        )),
    ]

    try:
        output: SearchQueriesOutput = structured_llm.invoke(messages)
        logger.info(
            "Planner generated %d queries for topic '%s'",
            len(output.queries),
            state["topic"],
        )
        return {"search_queries": output.queries}

    except Exception as e:
        logger.error("Planner-Node failed: %s", e)
        raise


def _queries_for_depth(depth: int) -> int:
    """translates search_depth (1–5) in a concrete Query count."""
    mapping = {1: 2, 2: 3, 3: 5, 4: 7, 5: 10}
    return mapping.get(depth, 5)


def replanner_node(state: ResearchState) -> dict:
    """
    Retry path: turns the evaluator's knowledge gaps into new search queries.
    Queries that were already sent to the search tool are filtered out, so the
    next researcher pass searches for something new. Runs without human review.

    Reads:   topic, persona, search_depth, knowledge_gaps, feedback, used_queries
    Writes:  validated_search_queries (empty list → nothing new to search)
    """
    structured_llm = get_llm().with_structured_output(SearchQueriesOutput)

    used = state.get("used_queries", [])
    gaps = state.get("knowledge_gaps") or []
    gap_text = (
        "\n".join(f"- {g}" for g in gaps)
        if gaps
        else state.get("feedback", "(no specific gaps reported)")
    )
    used_text = "\n".join(f"- {q}" for q in used) or "(none)"
    query_count = _queries_for_depth(state["search_depth"])

    messages = [
        SystemMessage(content=(
            f"You are a precise research planner for a {state['persona']}. "
            f"A first draft has been reviewed and has gaps. Create web search "
            f"queries that find the missing information."
        )),
        HumanMessage(content=(
            f"Topic: {state['topic']}\n\n"
            f"## Knowledge gaps to close\n{gap_text}\n\n"
            f"## Queries already used (do not repeat or rephrase them)\n{used_text}\n\n"
            f"Generate up to {query_count} new, precise search queries in English, "
            f"each targeting one of the gaps."
        )),
    ]

    try:
        output: SearchQueriesOutput = structured_llm.invoke(messages)
    except Exception as e:
        logger.error("Replanner node failed: %s", e)
        raise

    new_queries = _filter_new_queries(output.queries, used)
    logger.info(
        "Replanner: %d proposed, %d new after removing already used queries: %s",
        len(output.queries),
        len(new_queries),
        new_queries,
    )
    return {"validated_search_queries": new_queries}


def _query_key(query: str) -> str:
    """Comparison key for queries: case- and whitespace-insensitive."""
    return " ".join(query.lower().split())


def _filter_new_queries(candidates: list[str], used: list[str]) -> list[str]:
    """Drops candidates that were already used or repeat within the batch."""
    seen = {_query_key(q) for q in used}
    new: list[str] = []
    for query in candidates:
        key = _query_key(query)
        if key and key not in seen:
            seen.add(key)
            new.append(query.strip())
    return new


def _url_key(url: str | None) -> str | None:
    """Comparison key for URLs: no fragment, no trailing slash."""
    if not url:
        return None
    return urldefrag(url.strip())[0].rstrip("/") or None


def researcher_node(state: ResearchState) -> dict:
    """
    Runs validated search queries in parallel and stores each hit as a document.
    Hits whose URL is already in retrieved_docs (or earlier in this pass) are skipped.

    Reads:   validated_search_queries, retrieved_docs
    Writes:  retrieved_docs (new hits only), used_queries  ← both appended by reducers
    """
    queries = state["validated_search_queries"]
    search_tool = get_search_tool()

    logger.info(
        "Researcher started %d parallel queries (Loop %d)",
        len(queries),
        state.get("loop_count", 0),
    )

    def _search_one(query: str) -> dict:
        """Runs a single search. Errors are isolated – never propagated."""
        try:
            raw = search_tool.invoke(query)
            # Some tools (e.g. TavilySearch) report API errors as {"error": ...}
            # instead of raising; treat that as a failed query.
            if isinstance(raw, dict) and raw.get("error"):
                raise RuntimeError(str(raw["error"]))
            return {"query": query, "hits": normalize_search_results(raw), "error": None}
        except Exception as e:
            logger.warning("Query failed: '%s' → %s", query, e)
            return {"query": query, "hits": [], "error": str(e)}

    # max_workers=5: suitable for 2–10 queries; more threads offer
    # no benefit for I/O-bound tasks and only increase overhead.
    # executor.map keeps query order, so de-duplication is deterministic.
    with ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(_search_one, queries))

    successful = [r for r in results if r["error"] is None and r["hits"]]
    if not successful:
        raise RuntimeError(
            f"All {len(queries)} queries failed or returned no results. "
            "Check your network connection or switch the search provider."
        )

    seen = {_url_key(d.get("url")) for d in state.get("retrieved_docs", [])} - {None}
    new_docs: list[dict] = []
    duplicates = 0
    for result in successful:
        for hit in result["hits"]:
            key = _url_key(hit["url"])
            if key is not None and key in seen:
                duplicates += 1
                continue
            if key is not None:
                seen.add(key)
            new_docs.append({"query": result["query"], **hit})

    logger.info(
        "%d/%d queries successful: %d new documents, %d already-known URLs skipped.",
        len(successful),
        len(queries),
        len(new_docs),
        duplicates,
    )

    # No overwriting – the reducers in ResearchState handle the append.
    return {"retrieved_docs": new_docs, "used_queries": list(queries)}


def synthesizer_node(state: ResearchState) -> dict:
    """
    Synthesizes retrieved_docs into a structured report draft.

    Reads:   retrieved_docs, topic, persona, output_format, feedback (optional)
    Writes:  draft (Markdown string), sources (List[dict])

    Only URLs that the researcher actually retrieved are kept in sources and
    section references, each URL once.
    """
    structured_llm = get_llm().with_structured_output(SynthesisOutput)

    is_retry = bool(state.get("feedback")) and state.get("loop_count", 0) > 0
    logger.info(
        "Synthesizer started (Loop %d, retry=%s)",
        state.get("loop_count", 0),
        is_retry,
    )

    docs_text = _format_docs_for_prompt(state.get("retrieved_docs", []))

    feedback_block = ""
    if is_retry:
        feedback_block = (
            f"\n\n## IMPORTANT: Improvement Request (previous loop)\n"
            f"{state['feedback']}\n"
            f"Address these points explicitly in your new version.\n"
        )

    messages = [
        SystemMessage(content=(
            f"You are a precise research analyst and author. "
            f"You create a {state['persona']} on the given topic. "
            f"Your output format is: {state['output_format']}.\n\n"
            f"Work through these steps:\n"
            f"1. Analyze the provided sources for key statements\n"
            f"2. Identify 3–5 thematic focal points\n"
            f"3. Assign each source to the appropriate focal points\n"
            f"4. Write the sections based on this structure\n"
            f"5. Derive 3–5 key_findings as concise sentences"
        )),
        HumanMessage(content=(
            f"Topic: {state['topic']}\n"
            f"{feedback_block}\n"
            f"## Researched Sources\n\n{docs_text}"
        )),
    ]

    try:
        output: SynthesisOutput = structured_llm.invoke(messages)

        known_urls = {
            _url_key(d.get("url")) for d in state.get("retrieved_docs", [])
        } - {None}
        output = _restrict_to_known_urls(output, known_urls)

        draft = _build_draft_markdown(
            topic=state["topic"],
            persona=state["persona"],
            output=output,
        )

        sources = [
            {
                "url": src.url,
                "title": src.title,
                "snippet": src.snippet,
                "relevance_score": src.relevance_score,
            }
            for src in output.sources
        ]

        logger.info(
            "Synthesizer done: %d sections, %d sources",
            len(output.sections),
            len(sources),
        )
        return {"draft": draft, "sources": sources}

    except Exception as e:
        logger.error("Synthesizer node failed: %s", e)
        raise


# Private helper functions

def _format_docs_for_prompt(docs: list[dict], max_chars: int = 12_000) -> str:
    """
    Formats retrieved_docs as readable text for the prompt.
    Truncates to max_chars to preserve context window of local models.
    """
    lines: list[str] = []
    total = 0

    for i, doc in enumerate(reversed(docs), start=1):
        block = (
            f"[{i}] {doc.get('title') or 'Untitled'}\n"
            f"    URL: {doc.get('url') or 'N/A'}\n"
            f"    Query: {doc.get('query', 'N/A')}\n"
            f"    Content: {doc.get('content', '')}\n"
        )
        if total + len(block) > max_chars:
            lines.append(f"[... {len(docs) - i + 1} more sources truncated]")
            break
        lines.append(block)
        total += len(block)

    return "\n".join(lines)


def _restrict_to_known_urls(output: SynthesisOutput, known: set[str]) -> SynthesisOutput:
    """Removes URLs the researcher never retrieved and repeated URLs."""

    def _unique_known(urls: list[str]) -> list[str]:
        seen: set[str] = set()
        kept: list[str] = []
        for url in urls:
            key = _url_key(url)
            if key in known and key not in seen:
                seen.add(key)
                kept.append(url)
        return kept

    seen_sources: set[str] = set()
    sources = []
    for src in output.sources:
        key = _url_key(src.url)
        if key in known and key not in seen_sources:
            seen_sources.add(key)
            sources.append(src)

    dropped = len(output.sources) - len(sources)
    if dropped:
        logger.info("Synthesizer: dropped %d unknown or repeated source URLs.", dropped)

    sections = [
        section.model_copy(update={"source_urls": _unique_known(section.source_urls)})
        for section in output.sections
    ]
    return output.model_copy(update={"sources": sources, "sections": sections})


def _build_draft_markdown(
    topic: str,
    persona: str,
    output: SynthesisOutput,
) -> str:
    """Converts SynthesisOutput into a readable Markdown string."""
    parts: list[str] = [
        f"# {topic}",
        f"*{persona}*\n",
        "## Key Findings\n",
    ]

    for finding in output.key_findings:
        parts.append(f"- {finding}")

    parts.append("")

    for section in output.sections:
        parts.append(f"## {section.title}\n")
        parts.append(section.content)

        if section.source_urls:
            refs = ", ".join(f"[{url}]" for url in section.source_urls)
            parts.append(f"\n*Sources: {refs}*")

        parts.append("")

    return "\n".join(parts)

def evaluator_node(state: ResearchState) -> dict:
    """
    Evaluates draft quality and decides between retry or finalization.

    Reads:   draft, sources, topic, persona, search_depth, loop_count
    Writes:  confidence_score, feedback, knowledge_gaps, loop_count (incremented)
    """
    current_loop = state.get("loop_count", 0)
    new_loop_count = current_loop + 1

    logger.info("Evaluator started (Loop %d → %d)", current_loop, new_loop_count)

    # Safety net: router already stops retries at MAX_LOOP_COUNT, but guard here
    # if something bypasses the router.
    if new_loop_count > MAX_LOOP_COUNT:
        logger.warning(
            "Loop limit exceeded (%d). Forcing finalization.", new_loop_count
        )
        return {
            "loop_count": new_loop_count,
            "confidence_score": 0.5,
            "feedback": "Loop limit exceeded. Report will be finalized with current state.",
            "knowledge_gaps": [],
        }

    structured_llm = get_llm().with_structured_output(EvaluationOutput)

    source_count = len(state.get("sources", []))
    section_count = state.get("draft", "").count("\n## ")

    messages = [
        SystemMessage(content=(
            f"You are a strict quality reviewer for research reports.\n"
            f"Evaluate the draft for a '{state['persona']}' "
            f"with research depth {state['search_depth']}/5.\n\n"
            f"Evaluation criteria:\n"
            f"1. Source coverage: Are statements backed by sources? "
            f"   (Available: {source_count} sources)\n"
            f"2. Completeness: Are all relevant aspects for a "
            f"   {state['persona']} covered?\n"
            f"3. Structure: Are {section_count} sections sufficient "
            f"   for depth {state['search_depth']}/5?\n"
            f"4. Coherence: Are key findings supported by the report content?\n\n"
            f"Be critical. A score >= {MIN_CONFIDENCE_SCORE} means: ready for publication.\n\n"
            f"In knowledge_gaps, list up to 5 concrete facts or aspects that are missing "
            f"and that additional web searches could find. Keep each gap short."
        )),
        HumanMessage(content=(
            f"Topic: {state['topic']}\n\n"
            f"## Draft to evaluate\n\n{state.get('draft', '')}\n\n"
            f"## Available sources ({source_count})\n"
            + "\n".join(
                f"- {s.get('title', 'N/A')} | Score: {s.get('relevance_score', 0):.2f}"
                for s in state.get("sources", [])
            )
        )),
    ]

    try:
        output: EvaluationOutput = structured_llm.invoke(messages)

        logger.info(
            "Evaluator: score=%.2f, reasoning='%s'",
            output.confidence_score,
            output.reasoning[:80],
        )

        return {
            "confidence_score": output.confidence_score,
            "feedback": _build_feedback(output),
            "knowledge_gaps": output.knowledge_gaps,
            "loop_count": new_loop_count,
        }

    except Exception as e:
        logger.error("Evaluator node failed: %s", e)
        raise


def _build_feedback(output: EvaluationOutput) -> str:
    """Formats EvaluationOutput as a clear improvement request for the synthesizer."""
    lines = [
        f"Confidence Score: {output.confidence_score:.2f}/1.0",
        f"Assessment: {output.reasoning}",
    ]

    if output.improvement_suggestions:
        lines.append("\nConcrete improvements:")
        for suggestion in output.improvement_suggestions:
            lines.append(f"- {suggestion}")

    if output.knowledge_gaps:
        lines.append("\nKnowledge gaps:")
        for gap in output.knowledge_gaps:
            lines.append(f"- {gap}")

    return "\n".join(lines)


def finalizer_node(state: ResearchState) -> dict:
    """
    Transfers the validated draft into the final report.

    Reads:   draft, confidence_score, loop_count, sources
    Writes:  final_report
    """
    metadata = (
        f"\n\n---\n"
        f"*Confidence Score: {state.get('confidence_score', 0):.2f} | "
        f"Loops: {state.get('loop_count', 0)} | "
        f"Sources: {len(state.get('sources', []))}*"
    )

    final_report = state.get("draft", "") + metadata

    logger.info(
        "Report finalized. Score=%.2f, Loops=%d, Sources=%d",
        state.get("confidence_score", 0),
        state.get("loop_count", 0),
        len(state.get("sources", [])),
    )

    return {"final_report": final_report}


def human_review_node(state: ResearchState) -> dict:
    """
    HITL breakpoint: pauses the graph via interrupt() and hands the planner's
    queries to the caller (in run.py: printed to the terminal, where the user
    approves them with Enter or types comma-separated replacements).
    The graph resumes when the caller invokes it again with
    Command(resume={"validated_search_queries": [...]}) on the same thread_id.
    If the resume payload lacks that key, the planner's queries are used.

    Reads:   search_queries
    Writes:  validated_search_queries
    """
    # interrupt() pauses here. The dict payload is returned to the caller
    # under "__interrupt__".
    # graph.invoke(Command(resume={...}), config) resumes the graph.
    approved: dict = interrupt({
        "search_queries": state["search_queries"],
        "message": "Please validate or edit the search queries.",
    })

    validated = approved.get("validated_search_queries")
    if validated is None:
        logger.warning(
            "Resume payload missing 'validated_search_queries'; falling back to planner output."
        )
        validated = state["search_queries"]

    logger.info(
        "HITL completed: %d queries validated.", len(validated)
    )
    return {"validated_search_queries": validated}