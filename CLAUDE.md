# rag_lab — Claude Context

## Project Overview

- **Profile:** rag
- **LLM:** openai / gpt-4o-mini
- **Vector DB:** chroma
- **Embeddings:** text-embedding-3-small

## Source Layout

```
src/
├── main.py               Entry point
├── configs/config.py     All settings — load env vars here, never hardcode
├── dependencies.py       Dependency injection (FastAPI Depends)

├── ingestion/            loader → chunker → cleaner
├── embedding/            embedder wraps the embedding model
├── vectorstore/          client / indexer / retriever for chroma
├── rag/                  pipeline → prompt → generator (end-to-end RAG)
├── evaluation/           metrics and evaluator


├── api/                  routes, schemas, controllers
├── cache/                Redis semantic cache
├── monitoring/           tracing (OpenTelemetry) and Prometheus metrics
└── utils/                logger, helpers
```

## Key Conventions

- Config lives in `src/configs/config.py` — use `Settings` (pydantic-settings). Never hardcode keys.
- All I/O-bound functions must be `async def`.
- Use `src/utils/logger.py` for logging — no bare `print()` in production paths.
- Tests live in `tests/` — run with `uv run pytest`.
- `scripts/` contains one-off CLI scripts, not importable modules.

## Running Locally

```bash
cp .env.example .env
uv sync
uvicorn src.main:app --reload
```
