from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str
    openai_model_name: str = "gpt-4o"
    rag_dataset_path: str = "data/tickets.csv"
    rag_chroma_dir: str = "data/chroma"
    rag_collection_name: str = "tickets"
    rag_embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
