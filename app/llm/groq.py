"""Groq (OpenAI-compatible chat completions REST, JSON object mode)."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from app.llm.base import BaseLLM, Completion, LLMError
from app.llm.http import post_json

DEFAULT_MODEL = "llama-3.3-70b-versatile"
URL = "https://api.groq.com/openai/v1/chat/completions"
FREE_TIER_RPM = 30
FREE_TIER_TPM = 12_000


@dataclass
class GroqClient(BaseLLM):
    api_key: str = field(default="", repr=False)
    http: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=60.0), repr=False)
    temperature: float = 0.2

    def _complete(self, prompt: str) -> Completion:
        data = post_json(
            self.http,
            URL,
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "response_format": {"type": "json_object"},
            },
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"no text in Groq response: {str(data)[:200]}") from exc
        usage = data.get("usage") or {}
        return Completion(text, usage.get("prompt_tokens"), usage.get("completion_tokens"))
