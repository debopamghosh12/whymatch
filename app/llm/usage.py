"""Who an LLM call was for, and where calls are logged (llm_calls; scripts/llm_usage.py reads it)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import psycopg

if TYPE_CHECKING:
    from app.llm.base import CallRecord

logger = logging.getLogger(__name__)

# set by the bot / worker while handling one user's event or request
current_user: ContextVar[int | None] = ContextVar("llm_current_user", default=None)


@contextmanager
def for_user(user_id: int | None) -> Iterator[None]:
    token = current_user.set(user_id)
    try:
        yield
    finally:
        current_user.reset(token)


class DbUsageRecorder:
    """Inserts one llm_calls row per call (own short connection: works from any thread)."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def __call__(self, rec: CallRecord) -> None:
        with psycopg.connect(self.database_url, autocommit=True, connect_timeout=5) as conn:
            conn.execute(
                """INSERT INTO llm_calls (provider, model, step, user_id, prompt_tokens, completion_tokens,
                                          ok, error_kind, latency_ms)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (rec.provider, rec.model, rec.step, rec.user_id, rec.prompt_tokens, rec.completion_tokens,
                 rec.ok, rec.error_kind, rec.latency_ms),
            )
