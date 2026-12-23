import argparse
import base64
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from src.configs.config import settings

client = OpenAI(
    api_key=settings.ZHIPU_API_KEY,
    base_url=settings.ZHIPU_BASE_URL,
)

IMAGES_META_PATH = Path(settings.DATA_PROCESSED_DIR) / "images_meta.json"
CAPTIONS_PATH = Path(settings.DATA_PROCESSED_DIR) / "image_captions.json"
OVERRIDES_PATH = Path(settings.DATA_PROCESSED_DIR) / "image_overrides.json"

PROMPT_TEMPLATE = """你是汽车用户手册图片理解助手。判断这张图片是否对理解操作/功能/部件/警告有帮助。
上下文：
- 图片在文档中出现次数：{hash_count}
- 是否行内小图标：{inline}
- 附近文本：{nearby_text}

注意：
- 行内按键、仪表指示灯、小图标，只要对应某个操作或功能，useful=true。
- 模板性提示图标、页眉页脚 logo、水印、纯装饰，useful=false。
- caption 描述图中部件/图标/位置/颜色/状态/含义，最多 80 字，便于用户用文字搜索。
- 不要编造图中没有的内容。

只输出 JSON：
{{
  "useful": true 或 false,
  "kind": "inline_icon|dashboard_icon|part_location|operation_step|warning|decoration|other",
  "caption": "最多80字中文"
}}"""


def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def extract_json_obj(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        data = json.loads(text[start:end + 1])
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def call_vlm(image_path: Path, meta: dict, model: str) -> dict:
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    ext = image_path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"

    prompt = PROMPT_TEMPLATE.format(
        hash_count=meta.get("hash_count", 1),
        inline="是" if meta.get("inline") else "否",
        nearby_text=(meta.get("nearby_text") or "")[:200],
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    },
                ],
            }
        ],
        temperature=0,
        max_tokens=2000,
    )

    content = resp.choices[0].message.content or ""
    data = extract_json_obj(content)
    if not data:
        raise ValueError(f"VLM 输出不是 JSON: {content[:200]}")

    useful = bool(data.get("useful", True))
    caption = (data.get("caption") or "").strip()
    if useful and not caption:
        raise ValueError("useful=true 但 caption 为空")

    return {
        "useful": useful,
        "kind": data.get("kind", "other"),
        "caption": caption,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--force", action="store_true", help="重跑已有 ok 的图片")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default="")
    parser.add_argument("--sort", default="page", choices=["page", "hash"])
    parser.add_argument("--min-hash", type=int, default=0)
    parser.add_argument("--include-overridden", action="store_true")
    args = parser.parse_args()

    model = args.model or getattr(settings, "VISION_MODEL", "glm-4v-flash")

    images_meta = load_json(IMAGES_META_PATH, {})
    captions = load_json(CAPTIONS_PATH, {})
    overrides = load_json(OVERRIDES_PATH, {})

    now = datetime.now(timezone.utc).isoformat()

    # 人工覆盖优先级最高，直接写入 captions 视图（不强制写回文件也可）
    for image_id, ov in overrides.items():
        captions[image_id] = {
            "caption": ov.get("caption", ""),
            "useful": bool(ov.get("useful", False)),
            "kind": ov.get("kind", "decoration"),
            "status": "ok",
            "updated_at": now,
            "source": "manual",
            "note": ov.get("note", ""),
        }
    
    pending = []
    for image_id, meta in images_meta.items():
        if image_id in overrides:
            continue
        rec = captions.get(image_id)
        if args.force or not rec or rec.get("status") != "ok":
            pending.append((image_id, meta))

    print(
        f"[caption] total={len(images_meta)} pending={len(pending)} "
        f"done={len(images_meta) - len(pending)} limit={args.limit} model={model}"
    )

    if args.dry_run:
        show = pending
        if args.include_overridden:
            for image_id, meta in images_meta.items():
                if image_id not in {x[0] for x in pending}:
                    show.append((image_id, meta))

        show = [
            (iid, m) for iid, m in show
            if m.get("hash_count", 1) >= args.min_hash
        ]

        if args.sort == "hash":
            show.sort(key=lambda x: x[1].get("hash_count", 1), reverse=True)
        else:
            show.sort(key=lambda x: (x[1].get("page") or 0, x[0]))

        print(f"[caption] dry-run show={min(len(show), args.limit)} / {len(show)}")
        for image_id, meta in show[:args.limit]:
            print(
                f"{meta.get('hash_count', 1):>4}  {image_id}  "
                f"page={meta.get('page')}  inline={meta.get('inline')}  "
                f"{meta.get('image_path')}"
            )
        return

    todo = pending[:args.limit]
    ok = fail = 0
    project_root = Path(settings.IMAGE_DIR).parent.parent

    for i, (image_id, meta) in enumerate(todo, start=1):
        rel_path = meta.get("image_path", "")
        image_path = project_root / rel_path

        if not image_path.exists():
            print(f"[caption] 文件不存在: {image_path}")
            captions[image_id] = {
                "caption": "",
                "useful": False,
                "kind": "missing",
                "status": "failed",
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "error": "file not found",
            }
            fail += 1
            continue

        last_err = ""
        rec = None

        for attempt in range(3):
            try:
                rec = call_vlm(image_path, meta, model)
                break
            except Exception as e:
                last_err = str(e)
                print(f"[caption] {image_id} attempt={attempt + 1} failed: {e}")
                time.sleep(2)

        if rec is None:
            captions[image_id] = {
                "caption": "",
                "useful": False,
                "kind": "unknown",
                "status": "failed",
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "error": last_err,
            }
            fail += 1
        else:
            captions[image_id] = {
                "caption": rec["caption"],
                "useful": rec["useful"],
                "kind": rec["kind"],
                "status": "ok",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            ok += 1
            print(
                f"[caption] {i}/{len(todo)} {image_id} "
                f"useful={rec['useful']} kind={rec['kind']} "
                f"caption={rec['caption'][:60]}"
            )

        if i % args.batch_size == 0:
            save_json(CAPTIONS_PATH, captions)

    save_json(CAPTIONS_PATH, captions)

    print(f"[caption] done ok={ok} fail={fail} -> {CAPTIONS_PATH}")
    print("下一步：python -m scripts.ingest_data --skip-parse && python -m scripts.build_index")


if __name__ == "__main__":
    main()