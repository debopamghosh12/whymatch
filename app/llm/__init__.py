"""LLM clients behind one interface; the provider is chosen by LLM_PROVIDER.

Provider adapters talk to the REST APIs with httpx, so no provider SDK is needed.
"""

from __future__ import annotations

from typing import Literal

import httpx

from app.config import Settings, get_settings
from app.llm import gemini, groq
import logging

from app.llm.base import BaseLLM, CallRecord, Completion, LLMClient, LLMError, LLMOutputError, LLMQuotaExhausted
from app.llm.chain import AllQuotaExhausted, FallbackLLM
from app.llm.fake import FakeLLM
from app.llm.gemini import GeminiClient
from app.llm.groq import GroqClient
from app.llm.ratelimit import RateLimiter

__all__ = [
    "BaseLLM", "CallRecord", "Completion", "FakeLLM", "GeminiClient", "GroqClient", "LLMClient",
    "LLMError", "LLMOutputError", "LLMQuotaExhausted", "AllQuotaExhausted", "FallbackLLM", "RateLimiter",
    "get_llm", "rerank_chain", "step_chain",
]


Step = Literal["rerank", "agent", "resume"]
PROVIDERS = {"gemini": (gemini, GeminiClient, "gemini_api_key"), "groq": (groq, GroqClient, "groq_api_key")}
# steps on the same model share one limiter: provider limits (per minute and per day) are per model
_LIMITERS: dict[tuple, RateLimiter] = {}
logger = logging.getLogger(__name__)


def model_for(settings: Settings, step: Step | None = None) -> str | None:
    """LLM_MODEL_<STEP>, else LLM_MODEL, else the provider's default for that step, else None."""
    override = getattr(settings, f"llm_model_{step}", None) if step else None
    if override or settings.llm_model:
        return override or settings.llm_model
    module = PROVIDERS.get(settings.llm_provider, (None,))[0]
    return getattr(module, "STEP_DEFAULT_MODELS", {}).get(step) if module and step else None


def _client(s: Settings, provider: str, model: str | None, step: Step | None, recorder) -> BaseLLM:
    module, cls, key_name = PROVIDERS[provider]
    key = getattr(s, key_name)
    if key is None or not key.get_secret_value():
        raise ValueError(f"LLM_PROVIDER={provider} but {provider.upper()}_API_KEY is not set")
    model = model or module.DEFAULT_MODEL
    own = provider == s.llm_provider  # LLM_RPM / LLM_TPM describe the main provider
    rpm = (s.llm_rpm if own else None) or module.FREE_TIER_RPM
    tpm = (s.llm_tpm if own else None) or module.FREE_TIER_TPM
    limiter = _LIMITERS.setdefault((provider, model, rpm, tpm), RateLimiter(rpm, tpm))
    extra: dict = {}
    if step == "rerank":
        extra["temperature"] = s.llm_rerank_temperature
    if cls is GroqClient and s.llm_seed is not None:
        extra["seed"] = s.llm_seed
    return cls(
        model=model,
        limiter=limiter,
        step=step,
        recorder=recorder,
        **extra,
        api_key=key.get_secret_value(),
        http=httpx.Client(timeout=httpx.Timeout(s.llm_timeout_s, connect=10.0)),
    )


def step_chain(s: Settings, step: Step) -> list[tuple[str, str]]:
    """(provider, model) for a step: its primary model, then LLM_<STEP>_FALLBACK_MODELS.

    Entries: "model" (on LLM_PROVIDER), "provider:model", or a bare provider name for its
    default model. Providers without an API key and repeats are skipped."""
    primary = (s.llm_provider, model_for(s, step) or PROVIDERS[s.llm_provider][0].DEFAULT_MODEL)
    chain = [primary]
    for raw in (getattr(s, f"llm_{step}_fallback_models", "") or "").split(","):
        entry = raw.strip()
        if not entry:
            continue
        if entry in PROVIDERS:
            provider, model = entry, PROVIDERS[entry][0].DEFAULT_MODEL
        elif ":" in entry and entry.split(":", 1)[0] in PROVIDERS:
            provider, model = entry.split(":", 1)
        else:
            provider, model = s.llm_provider, entry
        key = getattr(s, PROVIDERS[provider][2])
        if key is None or not key.get_secret_value():
            logger.info("%s fallback %s:%s skipped (no %s)", step, provider, model, PROVIDERS[provider][2].upper())
            continue
        if (provider, model) not in chain:
            chain.append((provider, model))
    return chain


def rerank_chain(s: Settings) -> list[tuple[str, str]]:
    return step_chain(s, "rerank")


def get_llm(settings: Settings | None = None, step: Step | None = None, *, recorder=None) -> LLMClient:
    """Client for one pipeline step (model chosen by LLM_MODEL_<STEP> / LLM_MODEL / provider default).

    A step gets a FallbackLLM when LLM_<STEP>_FALLBACK_MODELS adds usable models (each
    model has its own daily quota). `recorder` (e.g. app.llm.usage.DbUsageRecorder) logs every call."""
    s = settings or get_settings()
    if s.llm_provider == "fake":
        return FakeLLM()
    if step is None:
        return _client(s, s.llm_provider, model_for(s, None), None, recorder)
    clients = [_client(s, provider, model, step, recorder) for provider, model in step_chain(s, step)]
    return clients[0] if len(clients) == 1 else FallbackLLM(clients)
