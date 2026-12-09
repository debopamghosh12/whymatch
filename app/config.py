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
    # per-step overrides (None: llm_model). Groq's free-tier limits are per model.
    llm_model_rerank: str | None = None
    llm_model_agent: str | None = None
    llm_model_resume: str | None = None
    rerank_n: int = 12  # jobs the LLM re-ranks per match run (demo, API)
    rerank_n_nightly: int = 16  # worker, nightly requests: no one is waiting, go deeper
    rerank_n_on_demand: int = 12  # worker, /matches: the user is waiting
    llm_rerank_temperature: float = 0.0  # re-ranking should be repeatable
    llm_seed: int | None = 42  # sent where the provider supports it (Groq); None: not sent
    # tried in order when the re-rank model's daily quota is used up: "model" (same provider),
    # "provider:model", or a provider name (its default model); entries without an API key are skipped
    llm_rerank_fallback_models: str = "groq:openai/gpt-oss-120b,gemini"
    llm_agent_fallback_models: str = "groq:openai/gpt-oss-20b,gemini"
    llm_resume_fallback_models: str = "groq:openai/gpt-oss-20b,gemini"
    rerank_batch_size: int = 5
    llm_timeout_s: float = 60.0
    llm_rpm: int | None = None  # requests/minute; None: the provider's free-tier default
    llm_tpm: int | None = None  # tokens/minute (estimated); None: the provider's default

    telegram_bot_token: SecretStr | None = None
    telegram_mode: Literal["polling", "webhook"] = "polling"
    telegram_webhook_url: str | None = None  # public https URL Telegram posts to (webhook mode)
    telegram_webhook_secret: SecretStr | None = None
    telegram_webhook_port: int = 8443  # local port the webhook server listens on

    on_demand_daily_limit: int = 3  # /matches requests per user per rolling 24 hours
    worker_poll_s: float = 5.0
    delivery_time: str = "08:00"  # nightly matches are sent from this local time
    delivery_timezone: str = "Asia/Kolkata"


@lru_cache
def get_settings() -> Settings:
    return Settings()
