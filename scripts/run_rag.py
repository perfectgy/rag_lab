import sys

from src.rag.pipeline import rag_answer


def main():
    if len(sys.argv) < 2:
        print('用法: python -m scripts.run_rag "你的问题"')
        return

    query = sys.argv[1]
    result = rag_answer(query)

    print("\n=== 回答 ===")
    print(result["answer"])

    print("\n=== 引用 ===")
    for c in result["citations"]:
        print(f"- {c['chunk_id']} source={c['source']} page={c['page']}")


if __name__ == "__main__":
    main()