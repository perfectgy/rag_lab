import re

from src.retrieval.hybrid import hybrid_search
from src.retrieval.rerank import llm_rerank
from src.rag.generator import generate_answer

def extract_used_chunk_ids(answer: str) -> set[str]:
    return set(re.findall(r"\[chunk_id[=:]([^\]]+)\]", answer or ""))

def rag_answer(query: str, recall_k: int = 10, rerank_top_n: int = 4) -> dict:
    candidates = hybrid_search(query, top_k=recall_k)
    reranked = llm_rerank(query, candidates, top_n=rerank_top_n)
    answer = generate_answer(query, reranked)

    used_ids = extract_used_chunk_ids(answer)
    if used_ids:
        final_chunks = [c for c in reranked if c["chunk_id"] in used_ids]
    else:
        final_chunks = reranked
        
    return {
        "query": query,
        "answer": answer,
        "citations": [
            {
                "chunk_id": c["chunk_id"],
                "source": c["source"],
                "page": c.get("page"),
            }
            for c in final_chunks
        ],
        "retrieved": reranked,
    }