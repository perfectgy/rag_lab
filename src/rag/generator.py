from openai import OpenAI

from src.configs.config import settings
from src.rag.prompt import RAG_SYSTEM_PROMPT, build_rag_user_prompt

_client = OpenAI(
    api_key=settings.ZHIPU_API_KEY,
    base_url=settings.ZHIPU_BASE_URL,
)


def generate_answer(query: str, chunks: list[dict]) -> str:
    prompt = build_rag_user_prompt(query, chunks)
    resp = _client.chat.completions.create(
        model="glm-5.3-flash",
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=900,
    )
    return resp.choices[0].message.content or ""