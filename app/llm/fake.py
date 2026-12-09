"""Deterministic LLM for tests: replies come from a responder function or a script."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from app.llm.base import BaseLLM, Completion


@dataclass
class FakeLLM(BaseLLM):
    """`responder(prompt) -> str | dict` decides each reply; a dict is sent as JSON.

    Alternatively pass `script`: replies returned in order (then the last one repeats).
    `prompts` records every prompt sent, retries included.
    """

    model: str = "fake-llm"
    provider: str = "fake"
    responder: Callable[[str], str | dict[str, Any]] | None = None
    script: list[str | dict[str, Any]] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)

    @classmethod
    def scripted(cls, replies: Iterable[str | dict[str, Any]]) -> FakeLLM:
        return cls(script=list(replies))

    def _complete(self, prompt: str, schema=None) -> Completion:
        self.prompts.append(prompt)
        if self.responder is not None:
            reply = self.responder(prompt)
        elif self.script:
            reply = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        else:
            reply = "{}"
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return Completion(text, prompt_tokens=len(prompt) // 4, completion_tokens=len(text) // 4)
