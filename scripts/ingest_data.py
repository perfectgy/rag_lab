import argparse
import json
import re
from pathlib import Path

from src.configs.config import settings
from src.ingestion.chunker import chunk_blocks
from src.ingestion.loader import load_all_blocks

BLOCKS_PATH = Path(settings.DATA_PROCESSED_DIR) / "blocks.jsonl"
IMAGES_META_PATH = Path(settings.DATA_PROCESSED_DIR) / "images_meta.json"
CAPTIONS_PATH = Path(settings.DATA_PROCESSED_DIR) / "image_captions.json"
CHUNKS_PATH = Path(settings.DATA_PROCESSED_DIR) / "chunks.jsonl"
OVERRIDES_PATH = Path(settings.DATA_PROCESSED_DIR) / "image_overrides.json"

ICON_PLACEHOLDER_RE = re.compile(r"\[图标:([a-f0-9]+)\]")


def load_manual_overrides() -> dict:
    if not OVERRIDES_PATH.exists():
        return {}
    data = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))
    out = {}
    for image_id, ov in data.items():
        out[image_id] = {
            "caption": ov.get("caption", ""),
            "useful": bool(ov.get("useful", False)),
            "kind": ov.get("kind", "decoration"),
            "status": "ok",
        }
    return out

def save_jsonl(path: Path, items: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    items = []
    if not path.exists():
        return items
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def apply_captions_to_blocks(blocks: list[dict], captions: dict):
    for b in blocks:
        if b.get("type") != "image":
            continue
        image_id = b.get("image_id", "")
        rec = captions.get(image_id)
        if rec:
            b["caption"] = rec.get("caption", "")
            b["useful"] = bool(rec.get("useful", True))
            b["caption_status"] = rec.get("status", "ok")
        else:
            b["caption"] = ""
            b["useful"] = True
            b["caption_status"] = "pending"

    repl_map = {}
    priority = {}

    for b in blocks:
        if b.get("type") != "image":
            continue
        image_id = b.get("image_id", "")
        if not image_id:
            continue

        status = b.get("caption_status", "pending")
        useful = b.get("useful", True)
        caption = (b.get("caption") or "").strip()

        if status == "ok" and useful and caption:
            val = f"[图标: {caption}]"
            p = 2
        elif status == "ok" and not useful:
            val = ""
            p = 1
        else:
            val = "[图标]"
            p = 0

        if image_id not in repl_map or p > priority.get(image_id, -1):
            repl_map[image_id] = val
            priority[image_id] = p

    def repl(match):
        image_id = match.group(1)
        return repl_map.get(image_id, "[图标]")

    for b in blocks:
        if b.get("type") in ("text", "heading", "table"):
            text = b.get("text") or ""
            if "[图标:" in text:
                b["text"] = ICON_PLACEHOLDER_RE.sub(repl, text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-parse", action="store_true", help="复用已有 blocks.jsonl")
    parser.add_argument("--include-pending-images", action="store_true")
    args = parser.parse_args()

    Path(settings.DATA_PROCESSED_DIR).mkdir(parents=True, exist_ok=True)

    if args.skip_parse and BLOCKS_PATH.exists() and IMAGES_META_PATH.exists():
        blocks = load_jsonl(BLOCKS_PATH)
        images_meta = load_json(IMAGES_META_PATH, {})
        print(f"[ingest] skip parse: blocks={len(blocks)} images={len(images_meta)}")
    else:
        blocks, images_meta = load_all_blocks()
        save_jsonl(BLOCKS_PATH, blocks)
        IMAGES_META_PATH.write_text(
            json.dumps(images_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[ingest] parsed: blocks={len(blocks)} images={len(images_meta)}")

    captions = load_json(CAPTIONS_PATH, {})
    overrides = load_manual_overrides()
    captions.update(overrides)
    apply_captions_to_blocks(blocks, captions)

    image_blocks = [b for b in blocks if b.get("type") == "image"]
    image_total = len(image_blocks)
    image_inline = sum(1 for b in image_blocks if b.get("inline"))
    image_standalone = image_total - image_inline
    image_ok = sum(
        1 for b in image_blocks
        if b.get("caption_status") == "ok" and b.get("useful") and (b.get("caption") or "").strip()
    )
    image_useless = sum(
        1 for b in image_blocks
        if b.get("caption_status") == "ok" and not b.get("useful")
    )
    image_pending = sum(1 for b in image_blocks if b.get("caption_status") == "pending")

    chunks = chunk_blocks(
        blocks,
        include_pending_images=args.include_pending_images,
    )
    save_jsonl(CHUNKS_PATH, chunks)

    by_type = {}
    for c in chunks:
        t = c.get("block_type", "text")
        by_type[t] = by_type.get(t, 0) + 1

    print(
        f"[ingest] chunks={len(chunks)} by_type={by_type} "
        f"image_blocks={image_total} inline={image_inline} standalone={image_standalone} "
        f"ok={image_ok} useless={image_useless} pending={image_pending}"
    )
    print(f"[ingest] -> {CHUNKS_PATH}")


if __name__ == "__main__":
    main()