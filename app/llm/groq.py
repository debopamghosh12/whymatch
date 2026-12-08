"""Groq (OpenAI-compatible chat completions REST, JSON object mode)."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from app.llm.base import BaseLLM, Completion, LLMError
from app.llm.http import post_json

# llama-3.3-70b-versatile was retired; gpt-oss-120b supports JSON mode, 131k context
DEFAULT_MODEL = "openai/gpt-oss-120b"
URL = "https://api.groq.com/openai/v1/chat/completions"
FREE_TIER_RPM = 30
FREE_TIER_TPM = 8_000  # x-ratelimit-limit-tokens for gpt-oss-120b on the free tier


@dataclass
class GroqClient(BaseLLM):
    api_key: str = field(default="", repr=False)
    http: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=60.0), repr=False)
    temperature: float = 0.2
    reasoning_effort: str | None = "low"  # gpt-oss only: less hidden reasoning, fewer tokens

    def _complete(self, prompt: str) -> Completion:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort and self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = self.reasoning_effort
        data = post_json(
            self.http,
            URL,
            body,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"no text in Groq response: {str(data)[:200]}") from exc
        usage = data.get("usage") or {}
        return Completion(text, usage.get("prompt_tokens"), usage.get("completion_tokens"))
