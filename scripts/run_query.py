import sys

from src.vectorstore.retriever import vector_search


def main():
    if len(sys.argv) < 2:
        print("用法: python -m scripts.run_query \"你的问题\"")
        return
    query = sys.argv[1]
    hits = vector_search(query, top_k=5)
    for i, h in enumerate(hits, start=1):
        print(f"\n[{i}] {h['chunk_id']} | source={h['source']} page={h['page']} dist={h['distance']:.4f}")
        print(h["text"][:400])


if __name__ == "__main__":
    main()