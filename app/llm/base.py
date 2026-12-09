"""LLM interface: one call, JSON in a pydantic schema out.

`BaseLLM` holds everything provider-independent: rate limiting, one retry when the
reply is not valid JSON for the schema, and logging tokens + latency per call.
Adapters only implement `_complete(prompt, schema) -> Completion`; an adapter may use the
schema for provider-enforced structured output (Groq strict json_schema), and the pydantic
validation here still runs as a second check.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ValidationError

from app.llm.ratelimit import RateLimiter

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

RETRY_NOTE = (
    "\n\nYour previous reply could not be used: {error}\n"
    "Reply again with ONLY a JSON object that matches the requested format. No prose, no code fences."
)


class LLMError(Exception):
    """The provider call failed (HTTP error, timeout, empty reply)."""


class LLMHTTPError(LLMError):
    """The provider answered with an HTTP error."""

    def __init__(self, status: int, body: object, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class LLMOutputError(LLMError):
    """The reply was not valid JSON for the schema, even after the retry."""


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    structured: bool = False  # the provider enforced the JSON schema


@dataclass(frozen=True)
class CallRecord:
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int
    ok: bool
    structured: bool = False


@runtime_checkable
class LLMClient(Protocol):
    @property
    def model_name(self) -> str: ...

    def generate_json(self, prompt: str, schema: type[T]) -> T: ...


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.I)


def parse_json(text: str, schema: type[T]) -> T:
    """Validate a reply; tolerates a ```json fence around the object."""
    cleaned = _FENCE.sub("", text.strip())
    return schema.model_validate(json.loads(cleaned))


@dataclass
class BaseLLM:
    model: str
    limiter: RateLimiter | None = None
    reserve_output_tokens: int = 1500  # added to the prompt estimate for tokens/minute limits
    calls: list[CallRecord] = field(default_factory=list)
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)

    @property
    def model_name(self) -> str:
        return self.model

    def _complete(self, prompt: str, schema: type[BaseModel] | None = None) -> Completion:  # pragma: no cover
        raise NotImplementedError

    def _call(self, prompt: str, schema: type[BaseModel] | None = None) -> Completion:
        ticket = None
        if self.limiter is not None:
            ticket = self.limiter.acquire(estimated_tokens=len(prompt) // 4 + self.reserve_output_tokens)
        start = self.clock()
        ok = False
        completion: Completion | None = None
        try:
            completion = self._complete(prompt, schema)
            ok = True
            return completion
        finally:
            latency_ms = int((self.clock() - start) * 1000)
            record = CallRecord(
                model=self.model,
                prompt_tokens=completion.prompt_tokens if completion else None,
                completion_tokens=completion.completion_tokens if completion else None,
                latency_ms=latency_ms,
                ok=ok,
                structured=bool(completion and completion.structured),
            )
            self.calls.append(record)
            if self.limiter is not None and record.prompt_tokens is not None:
                self.limiter.settle(ticket, record.prompt_tokens + (record.completion_tokens or 0))
            logger.info(
                "llm call model=%s ok=%s prompt_tokens=%s completion_tokens=%s latency_ms=%d",
                record.model, record.ok, record.prompt_tokens, record.completion_tokens, latency_ms,
            )

    def generate_json(self, prompt: str, schema: type[T]) -> T:
        completion = self._call(prompt, schema)
        try:
            return parse_json(completion.text, schema)
        except (ValueError, ValidationError) as exc:
            error = _short_error(exc)
            logger.warning("llm reply invalid for %s, retrying once: %s", schema.__name__, error)
        retry = self._call(prompt + RETRY_NOTE.format(error=error), schema)
        try:
            return parse_json(retry.text, schema)
        except (ValueError, ValidationError) as exc:
            raise LLMOutputError(f"invalid JSON for {schema.__name__} after retry: {_short_error(exc)}") from exc


def _short_error(exc: Exception) -> str:
    text = str(exc).replace("\n", " ")
    return text[:300]
