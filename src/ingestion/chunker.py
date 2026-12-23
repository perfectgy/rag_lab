import hashlib


def _sliding_window(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def make_chunk_id(source: str, page, idx: int, text: str) -> str:
    raw = f"{source}|{page}|{idx}|{text[:64]}"
    h = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"{source}:{page or 0}:{idx:04d}:{h}"


def _make_chunk(
    source,
    page,
    idx,
    text,
    section="",
    block_type="text",
    image_id="",
    image_path="",
    caption="",
):
    return {
        "chunk_id": make_chunk_id(source, page, idx, text),
        "source": source,
        "page": page,
        "text": text,
        "section": section,
        "block_type": block_type,
        "image_id": image_id,
        "image_path": image_path,
        "caption": caption,
    }


def chunk_blocks(
    blocks: list[dict],
    chunk_size: int = 400,
    overlap: int = 60,
    include_pending_images: bool = False,
) -> list[dict]:
    chunks = []

    buf = []
    buf_len = 0
    section = ""
    idx = 0

    current_source = None
    current_page = None

    def flush():
        nonlocal buf, buf_len, idx
        if not buf:
            return
        merged = "\n".join(buf).strip()
        if merged:
            chunks.append(_make_chunk(
                source=current_source,
                page=current_page,
                idx=idx,
                text=merged,
                section=section,
                block_type="text",
            ))
            idx += 1
        buf = []
        buf_len = 0

    for b in blocks:
        btype = b.get("type")
        source = b.get("source")
        page = b.get("page")

        if source != current_source or page != current_page:
            flush()
            current_source = source
            current_page = page
            idx = 0
            section = ""

        if btype == "heading":
            flush()
            section = (b.get("text") or "").strip()[:80]
            buf = [b.get("text", "").strip()]
            buf_len = len(buf[0])
            continue

        if btype == "table":
            flush()
            text = (b.get("text") or "").strip()
            if section:
                text = f"{section}\n{text}"
            chunks.append(_make_chunk(
                source=source,
                page=page,
                idx=idx,
                text=text,
                section=section,
                block_type="table",
            ))
            idx += 1
            continue

        if btype == "image":
            # 行内图占位已插入正文文本，不单独成 chunk
            if b.get("inline"):
                continue

            flush()

            status = b.get("caption_status", "pending")
            useful = b.get("useful", True)
            caption = (b.get("caption") or "").strip()

            if status == "ok" and useful and caption:
                chunks.append(_make_chunk(
                    source=source,
                    page=page,
                    idx=idx,
                    text=f"[图片] {caption}",
                    section=section,
                    block_type="image",
                    image_id=b.get("image_id", ""),
                    image_path=b.get("image_path", ""),
                    caption=caption,
                ))
                idx += 1
            elif include_pending_images:
                chunks.append(_make_chunk(
                    source=source,
                    page=page,
                    idx=idx,
                    text=f"[图片] 第{page}页（描述待生成）",
                    section=section,
                    block_type="image",
                    image_id=b.get("image_id", ""),
                    image_path=b.get("image_path", ""),
                    caption="",
                ))
                idx += 1
            continue

        text = (b.get("text") or "").strip()
        if not text:
            continue

        if len(text) > chunk_size:
            flush()
            for piece in _sliding_window(text, chunk_size, overlap):
                chunks.append(_make_chunk(
                    source=source,
                    page=page,
                    idx=idx,
                    text=piece,
                    section=section,
                    block_type="text",
                ))
                idx += 1
            continue

        if buf and buf_len + len(text) + 1 > chunk_size:
            flush()
        buf.append(text)
        buf_len += len(text) + 1

    flush()
    return chunks


def chunk_documents(docs: list[dict], chunk_size: int = 400, overlap: int = 60) -> list[dict]:
    blocks = []
    for d in docs:
        blocks.append({
            "type": "text",
            "text": d["text"],
            "source": d["source"],
            "page": d.get("page"),
        })
    return chunk_blocks(blocks, chunk_size=chunk_size, overlap=overlap)