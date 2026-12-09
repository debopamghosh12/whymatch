"""Sliding-window limiter for free-tier quotas: requests/minute and tokens/minute.

`acquire` reserves an estimate (prompt + room for the reply) and returns a ticket;
`settle(ticket, actual)` replaces the estimate with the tokens the provider reports, so
a generous reply reserve doesn't keep blocking the next call for a whole minute."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable

logger = logging.getLogger(__name__)

WINDOW_S = 60.0


class RateLimiter:
    def __init__(
        self,
        rpm: int | None,
        tpm: int | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rpm = rpm
        self.tpm = tpm
        self._clock = clock
        self._sleep = sleep
        self._events: deque[list] = deque()  # [time, tokens] (tokens settled after the call)
        self._lock = threading.Lock()
        self.waited_s = 0.0

    def _prune(self, now: float) -> None:
        while self._events and now - self._events[0][0] >= WINDOW_S:
            self._events.popleft()

    def _wait_needed(self, now: float, tokens: int) -> float:
        waits = [0.0]
        if self.rpm and len(self._events) >= self.rpm:
            waits.append(self._events[len(self._events) - self.rpm][0] + WINDOW_S - now)
        if self.tpm and self._events:
            used = sum(t for _, t in self._events)
            # free the oldest entries until this request fits
            for ts, t in self._events:
                if used + tokens <= self.tpm:
                    break
                used -= t
                waits.append(ts + WINDOW_S - now)
        return max(waits)

    def acquire(self, estimated_tokens: int = 0) -> list:
        tokens = min(estimated_tokens, self.tpm) if self.tpm else estimated_tokens
        with self._lock:
            while True:
                now = self._clock()
                self._prune(now)
                wait = self._wait_needed(now, tokens)
                if wait <= 0:
                    ticket = [now, tokens]
                    self._events.append(ticket)
                    return ticket
                logger.info("rate limit: waiting %.1fs", wait)
                self.waited_s += wait
                self._sleep(wait)

    def settle(self, ticket: list | None, actual_tokens: int | None) -> None:
        """Record what a call really used (prompt + completion) instead of its estimate."""
        if ticket is None or actual_tokens is None:
            return
        with self._lock:
            ticket[1] = min(actual_tokens, self.tpm) if self.tpm else actual_tokens

    # --- daily quota memory (shared by every client on this model) ------------------------------

    QUOTA_BLOCK_DEFAULT_S = 3600.0  # when the provider gives no "try again in"

    def block_quota(self, seconds: float | None) -> None:
        """The provider said the daily quota is used up: refuse calls for `seconds` (default 1h)."""
        with self._lock:
            self._quota_blocked_until = self._clock() + (seconds or self.QUOTA_BLOCK_DEFAULT_S)

    def quota_blocked_for(self) -> float:
        return max(0.0, getattr(self, "_quota_blocked_until", 0.0) - self._clock())

    def quota_blocked(self) -> bool:
        return self.quota_blocked_for() > 0
