import json
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from src.configs.config import settings

_bm25 = None
_chunks = None


def _tokenize(text: str) -> list[str]:
    return [w for w in jieba.lcut(text) if w.strip()]


def build_bm25() -> int:
    global _bm25, _chunks
    path = Path(settings.DATA_PROCESSED_DIR) / "chunks.jsonl"
    chunks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))

    corpus = [_tokenize(c["text"]) for c in chunks]
    _bm25 = BM25Okapi(corpus)
    _chunks = chunks
    return len(chunks)


def bm25_search(query: str, top_k: int = 5) -> list[dict]:
    global _bm25, _chunks
    if _bm25 is None:
        build_bm25()

    tokens = _tokenize(query)
    scores = _bm25.get_scores(tokens)

    ranked = sorted(
        [(i, float(s)) for i, s in enumerate(scores) if s > 0],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    hits = []
    for i, score in ranked:
        c = _chunks[i]
        hits.append({
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "source": c["source"],
            "page": c.get("page"),
            "score": score,
        })
    return hits