import pytest
from pydantic import ValidationError

from app.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("DATABASE_URL", "LLM_PROVIDER", "GEMINI_API_KEY", "GROQ_API_KEY", "LOG_LEVEL"):
        monkeypatch.delenv(key, raising=False)


def test_reads_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h:5432/d")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")

    s = Settings(_env_file=None)

    assert s.database_url == "postgresql://u:p@h:5432/d"
    assert s.llm_provider == "groq"
    assert s.groq_api_key.get_secret_value() == "gsk-test"
    assert "gsk-test" not in repr(s)


def test_defaults_and_empty_keys(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h/d")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    s = Settings(_env_file=None)

    assert s.llm_provider == "fake"
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.gemini_api_key is None


def test_database_url_required():
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h/d")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
