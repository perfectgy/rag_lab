from src.vectorstore.retriever import vector_search
from src.retrieval.bm25_retriever import bm25_search


def rrf_fuse(
    result_lists: list[list[dict]],
    k: int = 20,
    top_k: int = 10,
    weights: list[float] | None = None,
) -> list[dict]:
    if weights is None:
        weights = [1.0] * len(result_lists)

    scores: dict[str, float] = {}
    items: dict[str, dict] = {}

    for w, results in zip(weights, result_lists):
        for rank, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
            if cid not in items:
                items[cid] = item

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    fused = []
    for cid, score in ranked:
        item = dict(items[cid])
        item["rrf_score"] = score
        fused.append(item)
    return fused


def hybrid_search(
    query: str,
    top_k: int = 5,
    candidate_pool: int = 10,
    k: int = 20,
    w_vec: float = 0.4,
    w_bm25: float = 0.6,
) -> list[dict]:
    vec = vector_search(query, top_k=candidate_pool)
    bm25 = bm25_search(query, top_k=candidate_pool)
    return rrf_fuse(
        [vec, bm25],
        k=k,
        top_k=top_k,
        weights=[w_vec, w_bm25],
    )