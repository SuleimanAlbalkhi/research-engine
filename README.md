# Research Engine

A LangGraph agent that transforms a topic into a sourced research report — with human query approval, parallel web search, and a scored self-correction loop.

**Suleiman Albalkhi** · AI Engineering & Process Automation

[![CI](https://github.com/SuleimanAlbalkhi/research-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/SuleimanAlbalkhi/research-engine/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-latest-green) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Architecture

```
START → planner → human_review → researcher → synthesizer → evaluator
                                     ▲                          │
                                     │ new queries              │ score < MIN_CONFIDENCE_SCORE
                                     │                          │ and loop_count < MAX_LOOP_COUNT
                                     └─────── replanner ◄───────┤
                                                  │ no new      │ otherwise
                                                  │ queries     ▼
                                                  └───────────► finalizer → END
```

Two design decisions worth noting. `retrieved_docs` in the shared state uses an `Annotated[list, operator.add]` reducer rather than a plain overwrite, so evidence accumulates across retries. Each retry searches for something new: the evaluator names the knowledge gaps in the draft, the replanner turns them into new queries and drops any query that was already used, and the researcher skips URLs it has already retrieved. `MIN_CONFIDENCE_SCORE` and `MAX_LOOP_COUNT` live in `core/constants.py` as the single source of truth; both the router in `graph.py` and the guard in `evaluator_node` import from there, so there is no risk of the two diverging.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph `StateGraph` |
| LLM backends | Ollama (local) · OpenAI |
| Search backends | DuckDuckGo · Tavily |
| Structured outputs | Pydantic v2 + `with_structured_output` |
| Checkpointing (HITL) | LangGraph `MemorySaver` / `SqliteSaver` / `PostgresSaver` |
| Config | pydantic-settings (`.env`) |

---

## Project Structure

```
research-engine/
├── run.py                      # CLI entry point — runs the full pipeline interactively
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # + pytest, ruff
├── pyproject.toml              # ruff and pytest configuration
├── .env.example                # All supported config variables with defaults
│
├── core/
│   ├── state.py                # ResearchState TypedDict — the shared whiteboard
│   ├── graph.py                # StateGraph wiring and conditional routing
│   ├── nodes.py                # All seven node functions
│   ├── providers.py            # LLM and search tool factories (lru_cache, abstract types)
│   ├── config.py               # pydantic-settings Settings class, get_settings() singleton
│   └── constants.py            # MIN_CONFIDENCE_SCORE and MAX_LOOP_COUNT
│
├── schemas/
│   └── output_schemas.py       # Pydantic models for structured LLM outputs
│
└── tests/                      # pytest suite with mocked LLM and search
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt
# Only install the provider packages you actually need —
# langchain-ollama if using Ollama, langchain-openai if using OpenAI,
# langchain-tavily if using Tavily (DuckDuckGo needs no key).

# 2. Configure
cp .env.example .env

# 3. If using Ollama (default), start the server and pull the model
ollama serve
ollama pull qwen3.5:4b-q4_K_M

# 4. Run
python run.py
```

Run from the repository root so that `core.*` and `schemas.*` imports resolve correctly.

---

## Testing

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests replace the LLM and the search tool with scripted fakes, so they run offline and need neither Ollama nor an API key. They cover the routing after the evaluator (retry below `MIN_CONFIDENCE_SCORE`, stop at `MAX_LOOP_COUNT`), full graph runs through the human-review interrupt, new queries on every retry, de-duplication of queries and URLs, isolation of failed search queries, normalization of DuckDuckGo and Tavily results, opt-in tracing, and rejection of malformed LLM outputs by the Pydantic schemas. They do not test the quality of real LLM output. GitHub Actions runs ruff and pytest on every push.

---

## Human-in-the-Loop

After the planner generates search queries, the graph calls LangGraph's `interrupt()`, which pauses execution and surfaces the queries to the caller. In `run.py` this is a terminal prompt; in a UI it would be a review screen. Execution resumes only when the caller re-invokes the graph with `Command(resume={"validated_search_queries": [...]})`. Because the pause is persisted via a checkpointer, every invocation must include a `thread_id` in the config — without it LangGraph cannot match the resumed invocation to the correct saved state.

---

## Self-Correction Loop

After synthesis, the evaluator scores the draft from 0.0 to 1.0 and returns improvement suggestions plus a short list of knowledge gaps (at most five). If `confidence_score < 0.7` and `loop_count < 3`, the graph goes to the replanner, which turns the gaps into new search queries. Queries that were already searched are removed (ignoring case and whitespace); if none are left, the graph finalizes instead of searching again. The researcher stores each hit with its URL and skips URLs that are already in `retrieved_docs`, and the synthesizer keeps only URLs that were actually retrieved, each once, in the report's sources. Retry queries are logged but not sent back through human review. The loop ends when the draft reaches the threshold, when no new queries remain, or when the loop cap is hit. On each retry the synthesizer also receives the previous evaluator feedback and is asked to address it.

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | LLM backend: `ollama` or `openai` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `qwen3.5:4b-q4_K_M` | Model name to pull and serve |
| `OLLAMA_NUM_GPU` | — | Layers offloaded to GPU; unset = Ollama decides, `0` = CPU only |
| `OPENAI_API_KEY` | — | Required when `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `SEARCH_PROVIDER` | `duckduckgo` | Search backend: `duckduckgo` or `tavily` |
| `TAVILY_API_KEY` | — | Required when `SEARCH_PROVIDER=tavily` |
| `LANGSMITH_API_KEY` | — | Optional — LangSmith API key; tracing needs this *and* the flag below |
| `LANGCHAIN_TRACING_V2` | `false` | Set `true` to enable tracing (only takes effect with an API key) |
| `LANGCHAIN_PROJECT` | `research-engine` | LangSmith project name |

---

## Tracing (optional)

Tracing with LangSmith is opt-in. Set both values in `.env`:

```bash
LANGCHAIN_TRACING_V2=true
LANGSMITH_API_KEY=lsv2-...
LANGCHAIN_PROJECT=research-engine   # optional
```

pydantic-settings loads `.env` into the `Settings` object only, so `build_graph()` calls `configure_tracing()` (`core/config.py`), which copies these values into the process environment where LangChain reads them. Without an API key, tracing stays off even if the flag is set, and nothing is sent to LangSmith; the test suite checks that a full graph run in that case opens no network connection.

---

## Scope & limitations

- **Not evaluated quantitatively yet.** The repository contains no benchmark or evaluation set. The test suite checks control flow and schemas with a mocked LLM, not the content of real reports. Report quality depends on the search provider (DuckDuckGo or Tavily) and on the configured model.
- **The evaluator scores its own pipeline.** `confidence_score` is produced by the same LLM (`get_llm()`) that wrote the draft, and the router compares it against `MIN_CONFIDENCE_SCORE`. The score has not been validated against human labels; passing the threshold means the evaluator accepted the draft, not that the report is correct.
- **In-memory state.** `build_graph()` defaults to `MemorySaver`, and `run.py` uses that default, so checkpoints, including a paused human review, are lost when the process exits. `build_graph(checkpointer=...)` accepts a persistent saver, but none is configured.

---

## What I'd do differently at scale

- Turn LangSmith tracing on for every production run (it is opt-in today, see Tracing) and add evaluations on the traced runs; it is the fastest way to debug prompt regressions and score drift across runs.
- Replace `MemorySaver` with `PostgresSaver` so graph state survives restarts and multiple workers can share checkpoints without contention.
- Rewrite the researcher node with `asyncio` and an async search client — the current `ThreadPoolExecutor` works but carries thread overhead that async I/O avoids entirely.
- Expose `MIN_CONFIDENCE_SCORE` and `MAX_LOOP_COUNT` as runtime config rather than compile-time constants, so quality thresholds can be tuned per-use-case without a code change.
