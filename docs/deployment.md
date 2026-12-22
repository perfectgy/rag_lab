# rag_lab — Deployment Guide

## Local Development

```bash
cp .env.example .env   # fill in API keys
uv sync
uvicorn src.main:app --reload
```

## Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

Services started:
- API: http://localhost:8000

- Frontend: http://localhost:7860


- ChromaDB: http://localhost:8001


## Production Checklist

- [ ] Set `DEBUG=false` in `.env`
- [ ] Use secrets manager (AWS Secrets Manager, Vault) instead of `.env`
- [ ] Set `ALLOWED_ORIGINS` to your frontend domain
- [ ] Enable structured logging (replace `print` with `logging`)
- [ ] Set up monitoring (Prometheus + Grafana, or Datadog)
- [ ] Configure autoscaling on the API service
- [ ] Set up a CI/CD pipeline (see `.github/workflows/`)

## Environment Variables Reference

| Variable | Required | Description |
|---|---|---|

| `OPENAI_API_KEY` | ✓ | OpenAI API key |


| `DEBUG` | — | Enable debug mode (default: false) |
| `LOG_LEVEL` | — | Logging level (default: INFO) |
