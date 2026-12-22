from src.embedding.embedder import embed_texts
from src.vectorstore.client import get_collection


def main():
    texts = [
        "胎压警告灯亮起时，应尽快检查四个轮胎气压。",
        "发动机冷却液温度过高时，请立即停车并关闭发动机。",
        "更换雨刮片时，将雨刮臂轻轻拉起，按住卡扣取下旧片。",
    ]
    vectors = embed_texts(texts)
    print("embedded:", len(vectors), "dim:", len(vectors[0]))

    col = get_collection()
    col.add(
        ids=["t1", "t2", "t3"],
        documents=texts,
        embeddings=vectors,
    )

    qvec = embed_texts(["仪表盘显示胎压不足怎么办"])[0]
    res = col.query(query_embeddings=[qvec], n_results=2)
    for i in range(len(res["ids"][0])):
        print("hit:", res["ids"][0][i], "| dist:", res["distances"][0][i], "|", res["documents"][0][i])


if __name__ == "__main__":
    main()