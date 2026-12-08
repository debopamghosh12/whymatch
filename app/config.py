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
    llm_model: str | None = None  # None: the provider's default (see app/llm/)
    llm_timeout_s: float = 60.0
    llm_rpm: int | None = None  # requests/minute; None: the provider's free-tier default
    llm_tpm: int | None = None  # tokens/minute (estimated); None: the provider's default


@lru_cache
def get_settings() -> Settings:
    return Settings()
