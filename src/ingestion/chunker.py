import hashlib
import re


def _split_lines(text: str) -> list[str]:
    parts = re.split(r"\n{2,}", text)
    if len(parts) > 1:
        return [p.strip() for p in parts if p.strip()]

    # PDF 抽取通常只有单换行，按行切
    return [line.strip() for line in text.split("\n") if line.strip()]


STRUCT_PREFIXES = ("提示：", "警告：", "注意：", "说明：", "备注：")

NUMBERED_HEADING = re.compile(
    r"^\s*(\d+(\.\d+)*|[一二三四五六七八九十]+、|（[一二三四五六七八九十]+）)\s*\S+"
)

def _is_section_start(line: str, next_line: str = "") -> bool:
    s = line.strip()
    if not s:
        return False
    if s.startswith(STRUCT_PREFIXES):
        return True
    if NUMBERED_HEADING.match(s) and len(s) <= 40:
        return True
    # 短标题启发式：<=16 字、无句末标点、不是纯数字/页码、下一行较长
    if (
        len(s) <= 16
        and not re.search(r"[。！？；，,.;:：]$", s)
        and not re.fullmatch(r"[\d\s\-—]+", s)
        and next_line
        and len(next_line.strip()) >= 20
    ):
        return True
    return False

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


def chunk_documents(docs: list[dict], chunk_size: int = 400, overlap: int = 60) -> list[dict]:
    chunks = []
    for doc in docs:
        source = doc["source"]
        page = doc.get("page")
        text = doc["text"]
        lines = _split_lines(text)

        buf = []
        buf_len = 0
        idx = 0

        def flush():
            nonlocal buf, buf_len, idx
            if not buf:
                return
            merged = "\n".join(buf).strip()
            if merged:
                chunks.append({
                    "chunk_id": make_chunk_id(source, page, idx, merged),
                    "source": source,
                    "page": page,
                    "text": merged,
                })
                idx += 1
            buf = []
            buf_len = 0

        for i, line in enumerate(lines):
            next_line = lines[i + 1] if i + 1 < len(lines) else ""
            if _is_section_start(line, next_line) and buf:
                flush()

            if len(line) > chunk_size:
                flush()
                for piece in _sliding_window(line, chunk_size, overlap):
                    chunks.append({
                        "chunk_id": make_chunk_id(source, page, idx, piece),
                        "source": source,
                        "page": page,
                        "text": piece,
                    })
                    idx += 1
                continue

            if buf and buf_len + len(line) + 1 > chunk_size:
                flush()

            buf.append(line)
            buf_len += len(line) + 1

        flush()
    return chunks