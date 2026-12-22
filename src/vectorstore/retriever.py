from src.configs.config import settings
from src.embedding.embedder import embed_query
from src.vectorstore.client import get_collection


def vector_search(query: str, top_k: int = 5) -> list[dict]:
    col = get_collection()
    qvec = embed_query(query)
    res = col.query(
        query_embeddings=[qvec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    for i in range(len(ids)):
        hits.append({
            "chunk_id": ids[i],
            "text": docs[i],
            "source": metas[i].get("source"),
            "page": metas[i].get("page"),
            "distance": dists[i],
        })
    return hits