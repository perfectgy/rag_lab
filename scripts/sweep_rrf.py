import json
from pathlib import Path

from src.configs.config import settings
from src.retrieval.bm25_retriever import bm25_search
from src.retrieval.hybrid import rrf_fuse
from src.vectorstore.retriever import vector_search


def is_hit(hits, item):
    if not hits:
        return False
    gold_ids = set(item.get("gold_chunk_ids") or [])
    if gold_ids:
        return bool(gold_ids & {h.get("chunk_id") for h in hits})
    return False


def main():
    path = Path(settings.DATA_PROCESSED_DIR).parent / "eval" / "questions.json"
    questions = [q for q in json.loads(path.read_text(encoding="utf-8")) if q.get("reviewed")]
    answerable = [q for q in questions if q.get("answerable", True)]

    # 缓存两路结果，避免重复调用
    cache = {}
    for item in answerable:
        q = item["question"]
        cache[q] = (
            vector_search(q, top_k=10),
            bm25_search(q, top_k=10),
        )

    configs = []
    for k in (10, 20, 30, 60):
        for w_bm25 in (0.5, 0.6, 0.7):
            configs.append((k, 1 - w_bm25, w_bm25))

    for k, w_vec, w_bm25 in configs:
        recall = top1 = 0
        for item in answerable:
            q = item["question"]
            vec, bm25 = cache[q]
            hits = rrf_fuse([vec, bm25], k=k, top_k=5, weights=[w_vec, w_bm25])
            if is_hit(hits[:5], item):
                recall += 1
            if is_hit(hits[:1], item):
                top1 += 1
        n = len(answerable)
        print(f"k={k:2d} w_vec={w_vec:.1f} w_bm25={w_bm25:.1f} Recall@5={recall/n:.3f} Top1={top1/n:.3f}")


if __name__ == "__main__":
    main()