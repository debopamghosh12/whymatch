"""Try models in order when one's daily quota is used up (each has its own free-tier quota).

Only LLMQuotaExhausted moves to the next model. Other errors (bad JSON after the retry,
HTTP 5xx after its retry) are the caller's to handle, as with a single client. When every
model is exhausted, AllQuotaExhausted (an LLMQuotaExhausted) is raised: the run stops.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.llm.base import BaseLLM, CallRecord, LLMQuotaExhausted, T

logger = logging.getLogger(__name__)


class AllQuotaExhausted(LLMQuotaExhausted):
    pass


@dataclass
class FallbackLLM:
    clients: list[BaseLLM]
    calls: list[CallRecord] = field(default_factory=list)  # shared by every client in the chain
    last_model: str | None = None  # the model that produced the last successful reply

    def __post_init__(self) -> None:
        if not self.clients:
            raise ValueError("FallbackLLM needs at least one client")
        for c in self.clients:
            c.calls = self.calls

    @property
    def model_name(self) -> str:
        """The primary model (cache entries from any chain model are read, preferring this one)."""
        return self.clients[0].model_name

    @property
    def models(self) -> list[str]:
        return [c.model_name for c in self.clients]

    @property
    def limiter(self):
        return self.clients[0].limiter

    def generate_json(self, prompt: str, schema: type[T]) -> T:
        exhausted: list[LLMQuotaExhausted] = []
        for i, client in enumerate(self.clients):
            try:
                out = client.generate_json(prompt, schema)
            except LLMQuotaExhausted as exc:
                exhausted.append(exc)
                nxt = self.clients[i + 1].model_name if i + 1 < len(self.clients) else None
                logger.warning("daily quota exhausted for %s; %s", client.model_name,
                               f"falling back to {nxt}" if nxt else "no fallback model left")
                continue
            self.last_model = client.model_name
            return out
        hints = [e.retry_after_s for e in exhausted if e.retry_after_s]
        raise AllQuotaExhausted(429, None, "daily quota exhausted for every model: "
                                + ", ".join(self.models), retry_after_s=min(hints) if hints else None)
