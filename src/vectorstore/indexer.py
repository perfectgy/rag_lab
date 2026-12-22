import json
from pathlib import Path

from src.configs.config import settings
from src.embedding.embedder import embed_texts
from src.vectorstore.client import get_client, get_collection


BATCH_SIZE = 16


def load_chunks() -> list[dict]:
    path = Path(settings.DATA_PROCESSED_DIR) / "chunks.jsonl"
    chunks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def rebuild_index(reset: bool = True):
    client = get_client()
    if reset:
        try:
            client.delete_collection(settings.COLLECTION_NAME)
        except Exception:
            pass

    col = get_collection()
    chunks = load_chunks()
    total = len(chunks)
    print(f"[indexer] chunks={total}")

    for start in range(0, total, BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        vectors = embed_texts(texts)

        col.add(
            ids=[c["chunk_id"] for c in batch],
            documents=texts,
            embeddings=vectors,
            metadatas=[
                {
                    "source": c["source"],
                    "page": c["page"] if c["page"] is not None else 0,
                }
                for c in batch
            ],
        )
        print(f"[indexer] {min(start + BATCH_SIZE, total)}/{total}")

    print("[indexer] done")