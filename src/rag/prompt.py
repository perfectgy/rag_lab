RAG_SYSTEM_PROMPT = """你是汽车用户手册问答助手。
只能依据给定片段回答，不要编造。
回答要简洁明确，优先直接回答“怎么处理”，不要重复整段手册。
保留原文中的术语和缩写解释；首次出现缩写时必须连同原中文全称一起写出。
相关句子后标注来源 chunk_id，例如 [chunk_id:...]。
如果片段不足以回答，明确说“手册中未找到相关内容”。
"""


def build_rag_user_prompt(query: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[chunk_id={c['chunk_id']}] source={c['source']} page={c.get('page')}\n{c['text']}"
        for c in chunks
    )
    return f"问题：{query}\n\n相关片段：\n{context}"