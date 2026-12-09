"""Google Gemini (generativelanguage.googleapis.com REST, JSON response mode)."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from app.llm.base import BaseLLM, Completion, LLMError
from app.llm.http import post_json

DEFAULT_MODEL = "gemini-3.5-flash-lite"  # gemini-2.5-flash: 404 "no longer available to new users"
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
FREE_TIER_RPM = 10
FREE_TIER_TPM = 250_000


@dataclass
class GeminiClient(BaseLLM):
    api_key: str = field(default="", repr=False)
    http: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=60.0), repr=False)
    provider: str = "gemini"
    temperature: float = 0.2

    def _complete(self, prompt: str, schema=None) -> Completion:
        data = post_json(
            self.http,
            URL.format(model=self.model),
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": self.temperature, "responseMimeType": "application/json"},
            },
            headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError) as exc:
            reason = (data.get("promptFeedback") or {}).get("blockReason") or data.get("candidates", [{}])
            raise LLMError(f"no text in Gemini response: {str(reason)[:200]}") from exc
        usage = data.get("usageMetadata") or {}
        return Completion(text, usage.get("promptTokenCount"), usage.get("candidatesTokenCount"))
