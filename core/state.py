from __future__ import annotations

import operator
from typing import Annotated

from typing_extensions import NotRequired, TypedDict


class ResearchState(TypedDict):
    """
    The shared whiteboard for the entire research workflow. 
    Fields without the `NotRequired` attribute must be passed to `graph.invoke()`.
    Fields marked as `NotRequired` are populated by nodes during execution. Reducers (`Annotated` and `operator.add`) accumulate lists over loop iterations.
    """

    # Inputs
    topic: str
    persona: str
    search_depth: int
    output_format: str

    # Planner Node (search_queries) / human_review and replanner (validated_search_queries)
    search_queries: NotRequired[list[str]]
    validated_search_queries: NotRequired[list[str]]

    # Researcher Node
    # Every query that has been sent to the search tool, across all loops.
    # Reducer: appended, so the replanner can avoid repeating them.
    used_queries: NotRequired[Annotated[list[str], operator.add]]

    # One entry per search hit: {"query", "url", "title", "content"}. The researcher
    # skips URLs that are already present, so each URL appears at most once.
    # Reducer: `operator.add` appends new documents instead of replacing them.
    # Important for the self-correction loop – documents accumulate.
    retrieved_docs: NotRequired[Annotated[list[dict], operator.add]]

    # Synthesizer Node
    draft: NotRequired[str]
    sources: NotRequired[list[dict]] # JSON source directory from retrieved_docs 

    # Evaluater Node
    confidence_score: NotRequired[float]
    feedback: NotRequired[str]
    knowledge_gaps: NotRequired[list[str]]
    loop_count: NotRequired[int]

    # Final Output
    final_report: NotRequired[str]