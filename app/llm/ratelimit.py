"""Sliding-window limiter for free-tier quotas: requests/minute and tokens/minute."""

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
        self._events: deque[tuple[float, int]] = deque()  # (time, tokens)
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

    def acquire(self, estimated_tokens: int = 0) -> None:
        tokens = min(estimated_tokens, self.tpm) if self.tpm else estimated_tokens
        with self._lock:
            while True:
                now = self._clock()
                self._prune(now)
                wait = self._wait_needed(now, tokens)
                if wait <= 0:
                    self._events.append((now, tokens))
                    return
                logger.info("rate limit: waiting %.1fs", wait)
                self.waited_s += wait
                self._sleep(wait)
