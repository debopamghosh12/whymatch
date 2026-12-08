from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    database_url: str
    run_migrations_on_startup: bool = False
    log_level: str = "INFO"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embed_backend: Literal["local", "fake"] = "local"

    llm_provider: Literal["gemini", "groq", "fake"] = "fake"
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
