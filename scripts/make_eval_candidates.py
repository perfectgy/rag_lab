import json
import random
import re
from pathlib import Path

from openai import OpenAI

from src.configs.config import settings

client = OpenAI(
    api_key=settings.ZHIPU_API_KEY,
    base_url=settings.ZHIPU_BASE_URL,
)

random.seed(42)

MODEL_NAME = "glm-5.3-flash"
MAX_INPUT_CHARS = 800
MAX_OUTPUT_TOKENS = 4000


def load_chunks() -> list[dict]:
    path = Path(settings.DATA_PROCESSED_DIR) / "chunks.jsonl"
    chunks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def _is_good_eval_chunk(text: str) -> bool:
    """过滤不适合生成评测题的块：太短、纯数字、纯参数表。"""
    t = (text or "").strip()
    if len(t) < 120:
        return False
    if re.fullmatch(r"[\d\s\-—]+", t):
        return False
    if "。" not in t and "？" not in t:
        return False
    # 纯型号/参数表倾向：冒号很多、句号很少
    if t.count("：") >= 5 and t.count("。") <= 1:
        return False
    return True


def sample_source_chunks(chunks: list[dict], n: int = 15) -> list[dict]:
    candidates = [
        c for c in chunks
        if _is_good_eval_chunk(c.get("text", ""))
    ]
    print(f"[sample] total chunks={len(chunks)}, eligible={len(candidates)}")

    buckets: dict[int, list[dict]] = {}
    for c in candidates:
        page = c.get("page") or 0
        buckets.setdefault(page // 20, []).append(c)

    picked = []
    bucket_ids = list(buckets.keys())
    random.shuffle(bucket_ids)
    for bid in bucket_ids:
        if len(picked) >= n:
            break
        picked.append(random.choice(buckets[bid]))

    print(f"[sample] picked={len(picked)}")
    return picked


def _strip_code_fence(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_json(text: str, expect_list: bool = False):
    text = _strip_code_fence(text)
    if not text:
        return None

    # 先整体尝试
    try:
        data = json.loads(text)
        if expect_list:
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and isinstance(data.get("questions"), list):
                return data["questions"]
        else:
            if isinstance(data, dict):
                return data
            if isinstance(data, list) and data and isinstance(data[0], dict):
                return data[0]
    except Exception:
        pass

    # 回退：截取括号区间
    if expect_list:
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                return None
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                return None

    return None


def llm_generate(prompt: str, expect_list: bool = False, retry: int = 1):
    last_content = ""
    last_reasoning = ""

    for attempt in range(retry + 1):
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "你是评测集构造助手，只输出合法 JSON，不要输出解释。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
        msg = resp.choices[0].message
        content = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or ""

        data = _extract_json(content, expect_list=expect_list)
        if data is not None:
            return data

        last_content = content
        last_reasoning = reasoning
        print(
            f"[warn] 第 {attempt + 1} 次 JSON 解析失败，"
            f"content 长度={len(content)}，reasoning 长度={len(reasoning)}"
        )

    print("[warn] 多次失败，最后 content 前 300 字：")
    print(last_content[:300])
    if last_reasoning:
        print("[warn] 最后 reasoning_content 前 200 字：")
        print(str(last_reasoning)[:200])
    return None


def make_candidates_for_chunk(chunk: dict) -> list[dict]:
    text = chunk["text"][:MAX_INPUT_CHARS]
    prompt = f"""
阅读下面文档片段，生成 3 个候选评测问题，输出 JSON 对象：
{{
  "exact": {{"question": "...", "evidence_span": "..."}},
  "semantic": {{"question": "...", "evidence_span": "..."}},
  "confusing": {{"question": "...", "evidence_span": "..."}}
}}

要求：
- exact：使用原文中的关键词/参数/故障灯名，答案必须在本片段。
- semantic：用用户口语改写，尽量不用原文专有词，答案仍在本片段。
- confusing：问题容易被文档里相似主题干扰（如不同报警灯/不同系统），但正确答案在本片段。
- evidence_span 必须是片段原文中的连续子串。
- 不要生成文档中不存在的内容。

文档片段（source={chunk["source"]} page={chunk.get("page")}）：
{text}
"""
    data = llm_generate(prompt, expect_list=False)
    if not isinstance(data, dict):
        return []

    results = []
    for qtype in ("exact", "semantic", "confusing"):
        item = data.get(qtype)
        if isinstance(item, str):
            q = item.strip()
            ev = ""
        elif isinstance(item, dict):
            q = (item.get("question") or "").strip()
            ev = (item.get("evidence_span") or "").strip()
        else:
            continue

        if not q:
            continue

        ev_ok = bool(ev) and ev in chunk["text"]
        results.append({
            "question": q,
            "type": qtype,
            "answerable": True,
            "gold_chunk_ids": [chunk["chunk_id"]],
            "gold_page": chunk.get("page"),
            "source": chunk["source"],
            "evidence_span": ev if ev_ok else "",
            "needs_human_check": not ev_ok,
            "reviewed": False,
        })
    return results


def make_unanswerable_candidates(chunks: list[dict], n: int = 3) -> list[dict]:
    sample_pool = [c for c in chunks if _is_good_eval_chunk(c.get("text", ""))]
    if not sample_pool:
        sample_pool = chunks

    picked = random.sample(sample_pool, min(20, len(sample_pool)))
    sample_text = "\n".join(c["text"][:120] for c in picked)

    prompt = f"""
下面是某汽车手册的若干片段。请生成 {n} 个该手册很可能没有覆盖的“相邻领域”问题，输出 JSON 对象：
{{"questions": [{{"question": "..."}}, ...]}}

要求：问题与汽车使用相关，但主题明显不在常见用户手册范围内；不要生成手册可能包含的常规操作。

片段：
{sample_text}
"""
    data = llm_generate(prompt, expect_list=False)
    if isinstance(data, dict):
        arr = data.get("questions") or []
    else:
        arr = []

    results = []
    for item in arr[:n]:
        if isinstance(item, str):
            q = item.strip()
        elif isinstance(item, dict):
            q = (item.get("question") or "").strip()
        else:
            continue
        if not q:
            continue
        results.append({
            "question": q,
            "type": "unanswerable",
            "answerable": False,
            "gold_chunk_ids": [],
            "gold_page": None,
            "source": None,
            "evidence_span": "",
            "needs_human_check": True,
            "reviewed": False,
        })
    return results


def main():
    chunks = load_chunks()
    sources = sample_source_chunks(chunks, n=15)

    candidates = []
    seen = set()

    for idx, c in enumerate(sources, start=1):
        print(f"[gen] {idx}/{len(sources)} source={c['source']} page={c.get('page')} chunk={c['chunk_id']}")
        items = make_candidates_for_chunk(c)
        print(f"[gen]   -> {len(items)} candidates")
        for item in items:
            q = item["question"].strip()
            if q and q not in seen:
                seen.add(q)
                candidates.append(item)

    unans = make_unanswerable_candidates(chunks, n=3)
    print(f"[gen] unanswerable -> {len(unans)} candidates")
    for item in unans:
        if item["question"] not in seen:
            seen.add(item["question"])
            candidates.append(item)

    for i, item in enumerate(candidates, start=1):
        item["id"] = f"q{i:03d}"

    out_dir = Path(settings.DATA_PROCESSED_DIR).parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "questions_candidates.json"
    out_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")

    by_type: dict[str, int] = {}
    for c in candidates:
        by_type[c["type"]] = by_type.get(c["type"], 0) + 1

    print(f"generated {len(candidates)} candidates -> {out_path}")
    print(f"by_type={by_type}")
    print("请人工核对：删除歧义/重复题，确认 evidence_span 与 gold_chunk_ids，确认无答案题确实检索不到，然后把 reviewed 改为 true。")


if __name__ == "__main__":
    main()