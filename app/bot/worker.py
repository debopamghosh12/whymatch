"""Processes match_requests one at a time: engine (PROMPT_VERSION) -> one message per match.

A request that fails is marked failed (with the error) and the loop goes on: one user's
problem never stops the worker. Deliveries are recorded before sending, in a transaction
per match: if the send fails the row is rolled back, and the unique (user_id, job_id)
row means a job is never sent to a user twice.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any

import psycopg

from app.bot import queue, store
from app.display import display_title
from app.bot.messages import Outgoing, feedback_buttons, format_match
from app.bot.notifier import Notifier
from app.embeddings.base import Embedder
from app.llm.base import LLMClient
from app.matching.engine import PROMPT_VERSION, RERANK_N, Match, match_profile

logger = logging.getLogger(__name__)

STALE_CHECK_EVERY_S = 300


def match_details(m: Match) -> dict[str, Any]:
    h = m.hit
    where = h.group_locations or h.location or None
    if h.is_remote:
        where = f"{where} (remote)" if where else "Remote"
    return {
        "title": display_title(h.title, h.group_locations or h.location, h.country),
        "company": h.company,
        "location": where,
        "url": h.url,
        "seniority": h.seniority,
        "fit_score": m.fit_score,
        "low_confidence": m.low_confidence,
        "reasons": [{"claim": r.claim, "quote": r.quote, "profile_match": r.profile_match} for r in m.reasons],
        "concerns": m.concerns,
    }


@dataclass
class Outcome:
    delivered: int
    run_id: int | None = None
    profile_hash: str | None = None
    note: str = ""


@dataclass
class Worker:
    connect: Callable[[], AbstractContextManager[psycopg.Connection]]  # autocommit connections
    embedder: Embedder
    llm: LLMClient
    notifier: Notifier
    prompt_version: str = PROMPT_VERSION
    top_k: int = 3
    rerank_n: int = RERANK_N
    batch_size: int = 5
    sleep: Callable[[float], None] = time.sleep
    _last_stale_check: float = field(default=0.0, repr=False)

    def warm_up(self) -> float:
        """Load the embedding model and embed one query now, not on the first request.
        Returns the seconds it took (also logged)."""
        start = time.perf_counter()
        self.embedder.embed_query("software engineer python")
        seconds = time.perf_counter() - start
        logger.info("embedding model %s ready in %.1fs", self.embedder.model_name, seconds)
        return seconds

    def run_once(self) -> bool:
        """Claim and process one request. False if the queue had nothing due."""
        with self.connect() as conn:
            req = queue.claim(conn)
        if req is None:
            return False
        logger.info("request %s (%s) for user %s: started", req.id, req.kind, req.user_id)
        try:
            with self.connect() as conn:
                outcome = self.process(conn, req)
                queue.finish(conn, req.id, run_id=outcome.run_id, profile_hash=outcome.profile_hash,
                             delivered=outcome.delivered)
            logger.info("request %s: done, %d delivered %s", req.id, outcome.delivered, outcome.note)
        except Exception as exc:  # noqa: BLE001 - one user's failure must not stop the worker
            logger.exception("request %s for user %s failed", req.id, req.user_id)
            self._fail(req, f"{type(exc).__name__}: {exc}")
        return True

    def _fail(self, req: queue.MatchRequest, error: str) -> None:
        try:
            with self.connect() as conn:
                queue.fail(conn, req.id, error)
                user = store.get_user_by_id(conn, req.user_id)
            if user is not None and req.kind == "on_demand":
                self.notifier.send(Outgoing(user.chat_id, "Sorry, something went wrong while finding your "
                                            "matches. Please try /matches again later."))
        except Exception:  # noqa: BLE001
            logger.exception("could not record/notify failure of request %s", req.id)

    def process(self, conn: psycopg.Connection, req: queue.MatchRequest) -> Outcome:
        user = store.get_user_by_id(conn, req.user_id)
        if user is None:
            return Outcome(0, note="(user deleted)")
        if req.kind == "nightly" and user.paused:
            return Outcome(0, note="(paused)")
        prof = store.get_profile(conn, user.id)
        if prof is None:
            return Outcome(0, note="(no profile)")
        profile = prof[0]
        result = match_profile(conn, self.embedder, self.llm, profile, top_k=self.top_k,
                               rerank_n=self.rerank_n, batch_size=self.batch_size,
                               prompt_version=self.prompt_version,
                               exclude_job_ids=store.delivered_job_ids(conn, user.id))
        chat = user.chat_id
        if not result.matches:
            self.notifier.send(Outgoing(chat, "No new matches right now. I'll keep looking every night "
                                        "(new jobs come in daily)."))
            return Outcome(0, result.run_id, result.profile_hash)
        intro = "Good morning! ☀️ Your new matches:" if req.kind == "nightly" else "Here are your matches:"
        self.notifier.send(Outgoing(chat, intro))
        delivered = 0
        for m in result.matches:
            details = match_details(m)
            with conn.transaction():
                delivered_id = store.record_delivery(conn, user.id, m.hit.id, result.run_id, req.id, details)
                if delivered_id is None:
                    continue  # already sent to this user
                self.notifier.send(Outgoing(chat, format_match(details), feedback_buttons(delivered_id)))
            delivered += 1
        return Outcome(delivered, result.run_id, result.profile_hash)

    def run_forever(self, poll_s: float = 5.0, stop: Callable[[], bool] = lambda: False) -> None:
        backoff = poll_s
        while not stop():
            try:
                now = time.monotonic()
                if now - self._last_stale_check > STALE_CHECK_EVERY_S:
                    with self.connect() as conn:
                        n = queue.requeue_stale(conn)
                    if n:
                        logger.warning("re-queued %d stale request(s)", n)
                    self._last_stale_check = now
                if self.run_once():
                    backoff = poll_s
                    continue
                self.sleep(poll_s)
            except psycopg.OperationalError:
                logger.exception("database unavailable; retrying in %.0fs", backoff)
                self.sleep(backoff)
                backoff = min(backoff * 2, 300)
