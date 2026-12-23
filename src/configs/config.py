from dotenv import load_dotenv
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ZHIPU_API_KEY: str
    ZHIPU_BASE_URL: str = "https://open.bigmodel.cn/api/paas/v4/"
    EMBEDDING_MODEL: str = "embedding-3"
    EMBEDDING_DIM: int = 1024

    CHROMA_PATH: str = str(ROOT / "data" / "chroma")
    COLLECTION_NAME: str = "car_manual"

    DATA_RAW_DIR: str = str(ROOT / "data" / "raw")
    DATA_PROCESSED_DIR: str = str(ROOT / "data" / "processed")
    ENABLE_TABLE_EXTRACT: bool = True
    VISION_MODEL: str = "GLM-5.3-Flash"
    IMAGE_DIR: str = str(ROOT / "data" / "images")
    IMAGE_CAPTIONS_PATH: str = str (ROOT / "data" / "processed")

settings = Settings()