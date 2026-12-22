import json
from pathlib import Path

from src.configs.config import settings
from src.ingestion.cleaner import clean_text
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_all_documents


def main():
    docs = load_all_documents()
    if not docs:
        print("data/raw 下没有找到 .txt/.md/.pdf 文档")
        return

    for d in docs:
        d["text"] = clean_text(d["text"])

    chunks = chunk_documents(docs)
    out_dir = Path(settings.DATA_PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "chunks.jsonl"

    with out_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"docs={len(docs)} chunks={len(chunks)} -> {out_path}")


if __name__ == "__main__":
    main()