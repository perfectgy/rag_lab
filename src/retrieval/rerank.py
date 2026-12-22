import json
import re

from openai import OpenAI

from src.configs.config import settings

_client = OpenAI(
    api_key=settings.ZHIPU_API_KEY,
    base_url=settings.ZHIPU_BASE_URL,
)


def _extract_json_array(text: str) -> list[int]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    text = text.strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        data = json.loads(text[start:end + 1])
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    out = []
    for x in data:
        if isinstance(x, (int, float)):
            out.append(int(x))
        elif isinstance(x, str) and x.strip().lstrip("-").isdigit():
            out.append(int(x.strip()))
    return out


def llm_rerank(query: str, candidates: list[dict], top_n: int = 4) -> list[dict]:
    if not candidates:
        return []

    blocks = []
    for idx, c in enumerate(candidates):
        blocks.append(
            f"[{idx}] chunk_id={c['chunk_id']} page={c.get('page')}\n{c['text'][:300]}"
        )

    prompt = (
        f"用户问题：{query}\n\n"
        f"候选片段（编号从 0 开始）：\n" + "\n\n".join(blocks) + "\n\n"
        f"请只保留能直接回答该问题的片段，按相关性从高到低排序。"
        f"不能直接回答的片段不要选。"
        f"只输出 JSON 数组，元素为候选编号（如 [0, 2, 1]），最多 {top_n} 个。"
        f"不要输出解释。"
    )

    indices: list[int] = []
    for attempt in range(2):
        resp = _client.chat.completions.create(
            model="glm-5.3-flash",
            messages=[
                {"role": "system", "content": "你是检索相关性排序器，只输出 JSON 数组。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=1500,
        )
        msg = resp.choices[0].message
        content = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", "") or ""
        indices = _extract_json_array(content)
        print(
            f"[rerank] attempt={attempt + 1} candidates={len(candidates)} "
            f"content_len={len(content)} reasoning_len={len(str(reasoning))} "
            f"parsed={indices}"
        )
        if indices:
            break

    if not indices:
        print(f"[rerank] fallback: 无有效 indices，返回原始前 {top_n}")
        return candidates[:top_n]

    result = []
    seen = set()
    for i in indices:
        if 0 <= i < len(candidates):
            cid = candidates[i]["chunk_id"]
            if cid not in seen:
                seen.add(cid)
                result.append(candidates[i])
                if len(result) >= top_n:
                    break

    if not result:
        return candidates[:top_n]
    return result