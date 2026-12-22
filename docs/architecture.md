# rag_lab — Architecture

**Profile:** `rag` | **LLM:** `openai` | **Vector DB:** `chroma`

## Layer Overview

```
HTTP Request
    │
    ▼
src/api/          Routes → Controllers → Schemas
    │
    ▼
src/guardrails/   Input validation & content filtering  (agent/full)
    │
    ▼
src/cache/        Semantic cache (Redis) — return early on cache hit
    │ cache miss
    ▼

src/rag/          Query rewrite → Retrieval → Rerank → Generate
  ├── src/embedding/     Embed query
  ├── src/vectorstore/   Top-k search (chroma)
  └── src/ingestion/     (offline) Load → Chunk → Clean → Index


    │
    ▼
src/monitoring/   Trace spans + Prometheus metrics
    │
    ▼
Response
```

## Modules

### Ingestion (`src/ingestion/`)
Offline pipeline to prepare documents for retrieval.
- `loader.py` — load from PDF, web, files, databases
- `chunker.py` — split documents into retrieval chunks
- `cleaner.py` — normalise, deduplicate, filter noise

### Embedding (`src/embedding/`)
- `embedder.py` — wraps the `text-embedding-3-small` model; produces vectors
- `utils.py` — batching helpers and similarity utilities

### Vector Store (`src/vectorstore/`)
Interfaces with `chroma`.
- `client.py` — connection management
- `indexer.py` — batch upsert embeddings
- `retriever.py` — top-k similarity search

### RAG Core (`src/rag/`)
End-to-end retrieval-augmented generation.
- `pipeline.py` — orchestrates retrieve → rerank → generate
- `prompt.py` — prompt templates and formatters
- `generator.py` — `openai` / `gpt-4o-mini` wrapper



### API (`src/api/`)
FastAPI layer.
- `routes.py` — endpoint definitions
- `schemas.py` — Pydantic request / response models
- `controllers.py` — business logic called by routes

### Cache (`src/cache/`)
- `redis_client.py` — Redis connection and semantic cache helpers

### Monitoring (`src/monitoring/`)
- `tracing.py` — OpenTelemetry span instrumentation
- `metrics.py` — Prometheus counter / histogram definitions

### Config (`src/configs/`)
- `config.py` — `Settings` class (pydantic-settings, reads `.env`)

### Utils (`src/utils/`)
- `logger.py` — structured logging setup
- `helpers.py` — shared utilities
