# rag_lab

> Scaffolded with [create-ai-project](https://github.com/5pace4/ai-scaffold)

**Profile:** `rag` | **LLM:** `openai` (gpt-4o-mini) | **Vector DB:** `chroma`

## Quick Start

```bash
# 1. Copy and fill in environment variables
cp .env.example .env

# 2. Install dependencies
pip install -r requirements.txt
# or (recommended)
uv sync

# 3. Run the application
uvicorn src.main:app --reload
```

API docs: http://localhost:8000/docs

## Project Structure

```
rag_lab/
├── src/
│   ├── main.py               # Entry point (API / CLI)
│   ├── configs/
│   │   └── config.py         # Environment config & constants
│   ├── dependencies.py       # Dependency injection

│   ├── ingestion/            # Document loading, chunking, cleaning
│   ├── embedding/            # Embedding model wrapper
│   ├── vectorstore/          # Vector DB client, indexer, retriever
│   ├── rag/                  # RAG pipeline, prompts, generator
│   ├── evaluation/           # Metrics and evaluator


│   ├── api/                  # REST API routes, schemas, controllers
│   ├── cache/                # Redis semantic cache
│   ├── monitoring/           # Tracing and metrics
│   └── utils/                # Logger and helpers
├── data/
│   ├── raw/                  # Source documents
│   ├── processed/            # Chunked / cleaned data

│   └── embeddings/           # Persisted embedding cache

├── notebooks/                # Experiments and prototyping
├── scripts/                  # One-off utility scripts
├── tests/                    # Unit and integration tests


├── .env.example
├── requirements.txt
└── pyproject.toml
```

## Environment Variables

Copy `.env.example` → `.env` and set:

```bash

OPENAI_API_KEY=sk-...


```

## Development

```bash
uv run pytest                        # run tests
uv run ruff check src/ tests/        # lint
uv run mypy src/                     # type check
```

## License

MIT
