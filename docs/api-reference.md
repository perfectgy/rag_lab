# rag_lab — API Reference

Base URL: `http://localhost:8000`

Interactive docs: `http://localhost:8000/docs`

---

## `GET /health`

Returns service health status.

**Response**
```json
{"status": "ok", "app": "rag_lab"}
```

---


## `POST /query`

Submit a query and receive an AI-generated answer with sources.

**Request Body**
```json
{
  "query": "What is the refund policy?",
  "session_id": "optional-session-uuid",
  "top_k": 5
}
```

**Response**
```json
{
  "answer": "The refund policy states...",
  "sources": [
    {"content": "...", "source": "doc.pdf", "score": 0.92}
  ],
  "session_id": "optional-session-uuid"
}
```

**Errors**
| Code | Reason |
|------|--------|
| 422  | Empty query, query too long, or prompt injection detected |
| 500  | LLM or vector DB error |

---



