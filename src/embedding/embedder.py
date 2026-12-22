from openai import OpenAI

from src.configs.config import settings

_client = OpenAI(
    api_key=settings.ZHIPU_API_KEY,
    base_url=settings.ZHIPU_BASE_URL,
)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量调用智谱 embedding-3。"""
    if not texts:
        return []
    resp = _client.embeddings.create(
        model=settings.EMBEDDING_MODEL,
        input=texts,
        dimensions=settings.EMBEDDING_DIM,
    )
    # 保证顺序与输入一致
    return [item.embedding for item in resp.data]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]