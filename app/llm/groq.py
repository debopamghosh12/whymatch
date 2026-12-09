"""Groq (OpenAI-compatible chat completions REST, JSON object mode)."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from app.llm.base import BaseLLM, Completion, LLMError, LLMHTTPError
from app.llm.http import post_json
from app.llm.schema import NotStrictCompatible, strict_json_schema

# llama-3.3-70b-versatile was retired; gpt-oss-120b supports JSON mode, 131k context
DEFAULT_MODEL = "openai/gpt-oss-120b"  # agent and resume extraction
STEP_DEFAULT_MODELS = {"rerank": "openai/gpt-oss-20b"}  # strict schema, ~3x faster, own daily quota
URL = "https://api.groq.com/openai/v1/chat/completions"
FREE_TIER_RPM = 30
FREE_TIER_TPM = 8_000  # x-ratelimit-limit-tokens for gpt-oss-120b, gpt-oss-20b, qwen3.8-27b (free tier)
# Models with constrained decoding for response_format json_schema + strict (console.groq.com/docs/
# structured-outputs). Others (llama-*, qwen) get JSON object mode; pydantic validates either way.
STRICT_SCHEMA_MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")


@dataclass
class GroqClient(BaseLLM):
    api_key: str = field(default="", repr=False)
    http: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=60.0), repr=False)
    provider: str = "groq"
    temperature: float = 0.2
    seed: int | None = None  # Groq: best-effort deterministic sampling
    reasoning_effort: str | None = "low"  # gpt-oss only: less hidden reasoning, fewer tokens

    structured_outputs: bool = True  # strict json_schema where the model supports it

    def _complete(self, prompt: str, schema=None) -> Completion:
        structured = bool(schema is not None and self.structured_outputs and self.model in STRICT_SCHEMA_MODELS)
        response_format: dict = {"type": "json_object"}
        if structured:
            try:
                response_format = {"type": "json_schema", "json_schema": {
                    "name": schema.__name__, "strict": True, "schema": strict_json_schema(schema)}}
            except NotStrictCompatible:  # e.g. the agent's free-form tool args
                structured = False
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            **({"seed": self.seed} if self.seed is not None else {}),
            "response_format": response_format,
        }
        if self.reasoning_effort and self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = self.reasoning_effort
        try:
            data = post_json(
                self.http,
                URL,
                body,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
        except LLMHTTPError as exc:
            # JSON mode: Groq rejects output it can't parse as JSON with 400 json_validate_failed
            # and returns the text it generated. Hand that back so generate_json's validation and
            # single retry apply, as for any other invalid reply.
            error = exc.body.get("error", {}) if isinstance(exc.body, dict) else {}
            if exc.status == 400 and error.get("code") == "json_validate_failed":
                return Completion(str(error.get("failed_generation") or ""), structured=structured)
            raise
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"no text in Groq response: {str(data)[:200]}") from exc
        usage = data.get("usage") or {}
        return Completion(text, usage.get("prompt_tokens"), usage.get("completion_tokens"), structured=structured)
