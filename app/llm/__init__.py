"""LLM clients behind one interface; the provider is chosen by LLM_PROVIDER.

Provider adapters talk to the REST APIs with httpx, so no provider SDK is needed.
"""

from __future__ import annotations

import httpx

from app.config import Settings, get_settings
from app.llm import gemini, groq
from app.llm.base import BaseLLM, CallRecord, Completion, LLMClient, LLMError, LLMOutputError
from app.llm.fake import FakeLLM
from app.llm.gemini import GeminiClient
from app.llm.groq import GroqClient
from app.llm.ratelimit import RateLimiter

__all__ = [
    "BaseLLM", "CallRecord", "Completion", "FakeLLM", "GeminiClient", "GroqClient", "LLMClient",
    "LLMError", "LLMOutputError", "RateLimiter", "get_llm",
]


def get_llm(settings: Settings | None = None) -> LLMClient:
    s = settings or get_settings()
    if s.llm_provider == "fake":
        return FakeLLM()
    provider = {"gemini": (gemini, GeminiClient, s.gemini_api_key),
                "groq": (groq, GroqClient, s.groq_api_key)}[s.llm_provider]
    module, cls, key = provider
    if key is None or not key.get_secret_value():
        raise ValueError(f"LLM_PROVIDER={s.llm_provider} but {s.llm_provider.upper()}_API_KEY is not set")
    limiter = RateLimiter(s.llm_rpm or module.FREE_TIER_RPM, s.llm_tpm or module.FREE_TIER_TPM)
    return cls(
        model=s.llm_model or module.DEFAULT_MODEL,
        limiter=limiter,
        api_key=key.get_secret_value(),
        http=httpx.Client(timeout=httpx.Timeout(s.llm_timeout_s, connect=10.0)),
    )
