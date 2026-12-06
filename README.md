# Research Engine

A LangGraph agent that transforms a topic into a sourced research report — with human query approval, parallel web search, and a scored self-correction loop.

**Suleiman Albalkhi** · AI Engineering & Process Automation

[![CI](https://github.com/SuleimanAlbalkhi/research-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/SuleimanAlbalkhi/research-engine/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-latest-green)

---

## Architecture

```
START → planner → human_review → researcher → synthesizer → evaluator → ┐
                                      ▲                                  │
                                      └──────── retry ───────────────────┤ (conditional)
                                                                         │
                                                          finalizer → END┘
```

Two design decisions worth noting. `retrieved_docs` in the shared state uses an `Annotated[List, operator.add]` reducer rather than a plain overwrite — this means every retry iteration appends its search results to the previous ones instead of discarding them. Note that a retry re-runs the same validated queries, so the added results often overlap with what is already there. `MIN_CONFIDENCE_SCORE` and `MAX_LOOP_COUNT` live in `core/constants.py` as the single source of truth; both the router in `graph.py` and the guard in `evaluator_node` import from there, so there is no risk of the two diverging.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph `StateGraph` |
| LLM backends | Ollama (local) · OpenAI |
| Search backends | DuckDuckGo · Tavily (currently broken) |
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
│   ├── nodes.py                # All six node functions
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

The tests replace the LLM and the search tool with scripted fakes, so they run offline and need neither Ollama nor an API key. They cover the routing after the evaluator (retry below `MIN_CONFIDENCE_SCORE`, stop at `MAX_LOOP_COUNT`), full graph runs through the human-review interrupt, evidence accumulation across retries, isolation of failed search queries, and rejection of malformed LLM outputs by the Pydantic schemas. They do not test the quality of real LLM output. GitHub Actions runs ruff and pytest on every push.

---

## Human-in-the-Loop

After the planner generates search queries, the graph calls LangGraph's `interrupt()`, which pauses execution and surfaces the queries to the caller. In `run.py` this is a terminal prompt; in a UI it would be a review screen. Execution resumes only when the caller re-invokes the graph with `Command(resume={"validated_search_queries": [...]})`. Because the pause is persisted via a checkpointer, every invocation must include a `thread_id` in the config — without it LangGraph cannot match the resumed invocation to the correct saved state.

---

## Self-Correction Loop

After synthesis, the evaluator scores the draft from 0.0 to 1.0 and writes structured improvement suggestions back to state. The router then sends the graph back to the researcher if `confidence_score < 0.7` and `loop_count < 3`; otherwise it routes to the finalizer. There are two exit conditions: the draft reaches acceptable quality, or the loop cap is hit as a hard safety net. On each retry the synthesizer receives the previous evaluator feedback and is explicitly asked to address it.

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | LLM backend: `ollama` or `openai` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `qwen3.5:4b-q4_K_M` | Model name to pull and serve |
| `OLLAMA_NUM_GPU` | `0` | Read into `Settings` but currently not passed to `ChatOllama` (no effect) |
| `OPENAI_API_KEY` | — | Required when `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `SEARCH_PROVIDER` | `duckduckgo` | Search backend: `duckduckgo` or `tavily` |
| `TAVILY_API_KEY` | — | Required when `SEARCH_PROVIDER=tavily` (backend currently broken, see Scope & limitations) |
| `LANGSMITH_API_KEY` | — | Read into `Settings`; not yet passed to LangChain (see Scope & limitations) |
| `LANGCHAIN_TRACING_V2` | `false` | Read into `Settings`; not yet passed to LangChain |
| `LANGCHAIN_PROJECT` | `research-engine` | Read into `Settings`; not yet passed to LangChain |

---

## Scope & limitations

- **Not evaluated quantitatively yet.** The repository contains no benchmark or evaluation set. The test suite checks control flow and schemas with a mocked LLM, not the content of real reports. Report quality depends on the search provider (DuckDuckGo or Tavily) and on the configured model.
- **The evaluator scores its own pipeline.** `confidence_score` is produced by the same LLM (`get_llm()`) that wrote the draft, and the router compares it against `MIN_CONFIDENCE_SCORE`. The score has not been validated against human labels; passing the threshold means the evaluator accepted the draft, not that the report is correct.
- **In-memory state.** `build_graph()` defaults to `MemorySaver`, and `run.py` uses that default, so checkpoints, including a paused human review, are lost when the process exits. `build_graph(checkpointer=...)` accepts a persistent saver, but none is configured.
- **Tavily backend is broken.** `core/providers.py` imports `TavilySearchResults` from `langchain_tavily`, which `langchain-tavily` 0.2.18 (the version installed from the unpinned `requirements.txt` at the time of writing) does not export, so `SEARCH_PROVIDER=tavily` fails with an `ImportError`. DuckDuckGo is the only working search backend.
- **No tracing.** `Settings` reads `LANGSMITH_API_KEY` and `LANGCHAIN_TRACING_V2` from `.env`, but no code passes them on to LangChain, which reads them from the process environment. Setting them only in `.env` does not enable tracing.

---

## What I'd do differently at scale

- Wire up LangSmith tracing: `Settings` already reads `LANGCHAIN_TRACING_V2` and `LANGSMITH_API_KEY`, but they still need to be exported to the process environment; tracing is the fastest way to debug prompt regressions and score drift across runs.
- Replace `MemorySaver` with `PostgresSaver` so graph state survives restarts and multiple workers can share checkpoints without contention.
- Rewrite the researcher node with `asyncio` and an async search client — the current `ThreadPoolExecutor` works but carries thread overhead that async I/O avoids entirely.
- Expose `MIN_CONFIDENCE_SCORE` and `MAX_LOOP_COUNT` as runtime config rather than compile-time constants, so quality thresholds can be tuned per-use-case without a code change.
