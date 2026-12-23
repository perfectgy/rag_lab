import hashlib
import io
import re
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from src.configs.config import settings


def iter_raw_files():
    raw_dir = Path(settings.DATA_RAW_DIR)
    for p in sorted(raw_dir.glob("*")):
        if p.suffix.lower() in {".txt", ".md", ".pdf"}:
            yield p


def _overlaps(bbox1, bbox2, tol=5) -> bool:
    if not bbox1 or not bbox2:
        return False
    x1, y1, x2, y2 = bbox1
    a1, b1, a2, b2 = bbox2
    return not (x2 < a1 - tol or a2 < x1 - tol or y2 < b1 - tol or b2 < y1 - tol)


def _table_to_markdown(rows: list[list]) -> str:
    if not rows:
        return ""
    header = [str(c or "").strip() for c in rows[0]]
    if not any(header):
        header = [f"col{i+1}" for i in range(len(rows[0]))]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows[1:]:
        cells = [str(c or "").strip() for c in row]
        cells += [""] * (len(header) - len(cells))
        lines.append("| " + " | ".join(cells[:len(header)]) + " |")
    return "\n".join(lines)


def _is_invalid_image(width: int, height: int, size_bytes: int) -> bool:
    if width <= 1 or height <= 1:
        return True
    if size_bytes <= 0:
        return True
    return False


def _is_blank_or_transparent(image_bytes: bytes) -> bool:
    """全透明或纯单色（含全白/全黑）的图，人眼也无信息，可确定无效。"""
    try:
        img = Image.open(io.BytesIO(image_bytes))

        if img.mode in ("RGBA", "LA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            alpha = rgba.getchannel("A")
            if alpha.getextrema() == (0, 0):
                return True

        rgb = img.convert("RGB")
        extrema = rgb.getextrema()
        if all(mn == mx for mn, mx in extrema):
            return True

        return False
    except Exception:
        return False


def _extract_text_blocks(page, source: str, page_no: int, table_bboxes: list) -> list[dict]:
    d = page.get_text("dict")

    spans_all = []
    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        for line in b.get("lines", []):
            for span in line.get("spans", []):
                spans_all.append(span)

    size_counts = {}
    for s in spans_all:
        sz = round(float(s.get("size", 0)), 1)
        txt = s.get("text", "") or ""
        size_counts[sz] = size_counts.get(sz, 0) + len(txt)
    body_size = max(size_counts.items(), key=lambda x: x[1])[0] if size_counts else 10.0

    text_blocks = []
    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        bbox = b.get("bbox")
        if any(_overlaps(bbox, tb) for tb in table_bboxes):
            continue

        lines_out = []
        block_text_parts = []
        max_size = 0.0

        for line in b.get("lines", []):
            line_text = ""
            spans_out = []
            for span in line.get("spans", []):
                t = span.get("text", "") or ""
                if not t:
                    continue
                line_text += t
                max_size = max(max_size, float(span.get("size", 0)))
                spans_out.append({
                    "text": t,
                    "bbox": span.get("bbox"),
                })
            if line_text.strip():
                lines_out.append({
                    "text": line_text.strip(),
                    "bbox": line.get("bbox"),
                    "spans": spans_out,
                })
                block_text_parts.append(line_text.strip())

        text = "\n".join(block_text_parts).strip()
        if not text:
            continue

        is_heading = (
            max_size > body_size * 1.15
            and len(text) <= 40
            and not text.endswith(("。", "；", "，", ".", ";", ","))
        )

        text_blocks.append({
            "type": "heading" if is_heading else "text",
            "text": text,
            "source": source,
            "page": page_no,
            "bbox": bbox,
            "lines": lines_out,
        })

    return text_blocks


def _find_inline_host(image_bbox, text_blocks: list[dict]):
    """仅用版式结构判断是否行内图，不依赖任何内容词。"""
    ix1, iy1, ix2, iy2 = image_bbox
    ih = max(iy2 - iy1, 1)
    iw = max(ix2 - ix1, 1)

    best = None
    for tb in text_blocks:
        for line in tb.get("lines", []):
            lbbox = line.get("bbox")
            if not lbbox:
                continue
            lx1, ly1, lx2, ly2 = lbbox
            lh = max(ly2 - ly1, 1)

            overlap = min(iy2, ly2) - max(iy1, ly1)
            if overlap <= 0:
                continue

            if ih > max(lh * 1.8, 24):
                continue

            if ix2 < lx1 - 30 or ix1 > lx2 + 30:
                continue

            ratio = overlap / max(min(ih, lh), 1)
            if ratio < 0.4:
                continue

            line_width = max(lx2 - lx1, 1)
            if iw > line_width * 0.6 and iw > 120:
                continue

            if best is None or ratio > best[0]:
                best = (ratio, tb, line)

    return best


def _insert_placeholder(line: dict, image_id: str, image_bbox):
    spans = line.get("spans") or []
    placeholder = {
        "text": f" [图标:{image_id}] ",
        "bbox": image_bbox,
    }

    x = image_bbox[0]
    insert_idx = len(spans)
    for i, sp in enumerate(spans):
        sb = sp.get("bbox")
        if sb and sb[0] > x:
            insert_idx = i
            break

    spans.insert(insert_idx, placeholder)
    line["spans"] = spans
    line["text"] = "".join(s.get("text", "") for s in spans).strip()


def _nearest_text(image_bbox, text_blocks: list[dict], context: str) -> str:
    if not text_blocks:
        return (context or "")[:120]

    ix1, iy1, ix2, iy2 = image_bbox
    best = None
    best_dist = 1e9

    for tb in text_blocks:
        bbox = tb.get("bbox")
        if not bbox:
            continue
        tx1, ty1, tx2, ty2 = bbox

        if iy2 < ty1:
            dist = ty1 - iy2
        elif iy1 > ty2:
            dist = iy1 - ty2
        else:
            dist = 0

        if dist < best_dist:
            best_dist = dist
            best = tb

    if best:
        return (best.get("text") or "")[:120]
    return (context or "")[:120]


def parse_pdf_blocks(path: Path) -> tuple[list[dict], dict[str, dict]]:
    doc = fitz.open(str(path))
    source = path.name
    image_dir = Path(settings.IMAGE_DIR) / path.stem
    image_dir.mkdir(parents=True, exist_ok=True)

    project_root = Path(settings.IMAGE_DIR).parent.parent

    pages_data = []
    all_image_records = []
    invalid_count = 0
    blank_count = 0

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_no = page_idx + 1

        page_text = page.get_text("text") or ""
        context = re.sub(r"\s+", " ", page_text).strip()[:200]

        table_bboxes = []
        table_blocks = []

        if getattr(settings, "ENABLE_TABLE_EXTRACT", True):
            try:
                finder = page.find_tables()
                for tab in finder.tables:
                    rows = tab.extract()
                    md = _table_to_markdown(rows)
                    if md.strip():
                        table_bboxes.append(tab.bbox)
                        table_blocks.append({
                            "type": "table",
                            "text": md,
                            "source": source,
                            "page": page_no,
                            "bbox": tab.bbox,
                        })
            except Exception as e:
                print(f"[loader] find_tables 失败 page={page_no}: {e}")

        text_blocks = _extract_text_blocks(page, source, page_no, table_bboxes)

        image_records = []

        try:
            image_infos = page.get_images(full=True)
        except Exception:
            image_infos = []

        for img_info in image_infos:
            xref = img_info[0]
            try:
                img_dict = doc.extract_image(xref)
            except Exception:
                continue
            if not img_dict:
                continue

            image_bytes = img_dict.get("image")
            if not image_bytes:
                continue

            width = int(img_dict.get("width") or img_info[2] or 0)
            height = int(img_dict.get("height") or img_info[3] or 0)
            ext = (img_dict.get("ext") or "png").lower()

            if _is_invalid_image(width, height, len(image_bytes)):
                invalid_count += 1
                continue

            if _is_blank_or_transparent(image_bytes):
                blank_count += 1
                continue

            try:
                rects = page.get_image_rects(xref)
            except Exception:
                rects = []

            if not rects:
                continue

            image_id = hashlib.sha1(image_bytes).hexdigest()[:12]
            img_name = f"{image_id}.{ext}"
            img_path = image_dir / img_name
            if not img_path.exists():
                img_path.write_bytes(image_bytes)

            rel_path = img_path.relative_to(project_root).as_posix()

            for rect in rects:
                bbox = tuple(rect)
                if any(_overlaps(bbox, tb) for tb in table_bboxes):
                    continue

                rec = {
                    "image_id": image_id,
                    "image_path": rel_path,
                    "width": width,
                    "height": height,
                    "bbox": bbox,
                    "page": page_no,
                    "source": source,
                    "context": context,
                }
                image_records.append(rec)

        pages_data.append({
            "page_no": page_no,
            "source": source,
            "context": context,
            "text_blocks": text_blocks,
            "table_blocks": table_blocks,
            "image_records": image_records,
        })
        all_image_records.extend(image_records)

    doc.close()

    hash_counts = Counter(r["image_id"] for r in all_image_records)

    images_meta: dict[str, dict] = {}
    all_blocks: list[dict] = []

    for pd in pages_data:
        page_no = pd["page_no"]
        source = pd["source"]
        context = pd["context"]
        text_blocks = pd["text_blocks"]
        image_blocks = []

        for rec in pd["image_records"]:
            image_id = rec["image_id"]
            image_bbox = rec["bbox"]

            host = _find_inline_host(image_bbox, text_blocks)
            inline = False
            nearby_text = ""

            if host:
                inline = True
                _, _, line = host
                nearby_text = (line.get("text") or "")[:120]
                _insert_placeholder(line, image_id, image_bbox)
            else:
                nearby_text = _nearest_text(image_bbox, text_blocks, context)

            hash_count = hash_counts.get(image_id, 1)

            image_blocks.append({
                "type": "image",
                "text": f"[图片] 第{page_no}页",
                "caption": "",
                "caption_status": "pending",
                "useful": True,
                "image_id": image_id,
                "image_path": rec["image_path"],
                "source": source,
                "page": page_no,
                "bbox": image_bbox,
                "inline": inline,
                "nearby_text": nearby_text,
                "hash_count": hash_count,
            })

            if image_id not in images_meta:
                images_meta[image_id] = {
                    "image_id": image_id,
                    "source": source,
                    "page": page_no,
                    "image_path": rec["image_path"],
                    "width": rec["width"],
                    "height": rec["height"],
                    "context": context,
                    "inline": inline,
                    "nearby_text": nearby_text,
                    "hash_count": hash_count,
                }

        for tb in text_blocks:
            if "lines" in tb:
                tb["text"] = "\n".join(
                    (line.get("text") or "") for line in tb["lines"]
                ).strip()
                tb.pop("lines", None)

        page_blocks = text_blocks + pd["table_blocks"] + image_blocks
        page_blocks.sort(key=lambda x: (
            (x.get("bbox") or [0, 0, 0, 0])[1],
            (x.get("bbox") or [0, 0, 0, 0])[0],
        ))
        all_blocks.extend(page_blocks)

    print(
        f"[loader] {source}: blocks={len(all_blocks)} "
        f"images_unique={len(images_meta)} image_blocks={len(all_image_records)} "
        f"invalid={invalid_count} blank={blank_count}"
    )
    return all_blocks, images_meta


def load_all_blocks() -> tuple[list[dict], dict[str, dict]]:
    all_blocks = []
    all_images = {}

    for path in iter_raw_files():
        print(f"[loader] reading {path.name}")
        if path.suffix.lower() == ".pdf":
            blocks, images = parse_pdf_blocks(path)
            all_blocks.extend(blocks)
            all_images.update(images)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for para in re.split(r"\n{2,}", text):
                if para.strip():
                    all_blocks.append({
                        "type": "text",
                        "text": para.strip(),
                        "source": path.name,
                        "page": None,
                        "bbox": None,
                    })

    return all_blocks, all_images


def load_all_documents() -> list[dict]:
    blocks, _ = load_all_blocks()
    grouped = {}
    for b in blocks:
        key = (b["source"], b["page"])
        grouped.setdefault(key, []).append(b["text"])
    return [
        {"text": "\n\n".join(texts), "source": source, "page": page}
        for (source, page), texts in grouped.items()
    ]