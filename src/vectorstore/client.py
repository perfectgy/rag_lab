import chromadb

from src.configs.config import settings

_client = chromadb.PersistentClient(path=settings.CHROMA_PATH)

def get_client():
    return _client

def get_collection():
    return _client.get_or_create_collection(
        name=settings.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )