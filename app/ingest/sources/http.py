"""Shared HTTP fetching: timeouts, bounded retries with exponential backoff."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = httpx.Timeout(20.0, connect=5.0)
USER_AGENT = "WhyMatch/0.1 (job board ingestion)"
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
MAX_RETRY_AFTER_S = 30.0


class FetchError(Exception):
    """A board could not be fetched."""


class BoardNotFound(FetchError):
    """The board does not exist (HTTP 404)."""


def make_client(**kwargs: Any) -> httpx.Client:
    return httpx.Client(
        timeout=DEFAULT_TIMEOUT,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        follow_redirects=True,
        **kwargs,
    )


@dataclass
class HttpFetcher:
    client: httpx.Client
    retries: int = 2
    backoff_s: float = 1.0
    sleep: Callable[[float], None] = field(default=time.sleep)

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        return self._request_json("GET", url, params=params)

    def post_json(self, url: str, body: Any, params: dict[str, Any] | None = None) -> Any:
        return self._request_json("POST", url, params=params, body=body)

    def _request_json(
        self, method: str, url: str, *, params: dict[str, Any] | None = None, body: Any = None
    ) -> Any:
        last_error: FetchError | None = None
        wait = 0.0
        for attempt in range(self.retries + 1):
            if attempt:
                wait = max(wait, self.backoff_s * 2 ** (attempt - 1))
                logger.info("retrying %s in %.1fs (%s)", url, wait, last_error)
                self.sleep(wait)
                wait = 0.0
            try:
                resp = self.client.request(method, url, params=params, json=body)
            except httpx.TransportError as exc:  # connect/read timeouts, DNS, resets
                last_error = FetchError(f"{type(exc).__name__}: {exc}")
                continue

            if resp.status_code == 404:
                raise BoardNotFound(f"HTTP 404 for {url}")
            if resp.status_code in RETRYABLE_STATUS:
                last_error = FetchError(f"HTTP {resp.status_code} for {url}")
                wait = _retry_after(resp)
                continue
            if resp.is_error:
                raise FetchError(f"HTTP {resp.status_code} for {url}")
            try:
                return resp.json()
            except ValueError as exc:
                raise FetchError(f"invalid JSON from {url}: {exc}") from exc

        assert last_error is not None
        raise last_error


def _retry_after(resp: httpx.Response) -> float:
    try:
        return min(float(resp.headers.get("Retry-After", "0")), MAX_RETRY_AFTER_S)
    except ValueError:
        return 0.0
