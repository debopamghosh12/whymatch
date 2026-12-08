"""POST JSON to a provider with a timeout and one retry on 429 / 5xx / transport errors."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from app.llm.base import LLMError, LLMHTTPError

logger = logging.getLogger(__name__)

RETRYABLE = {408, 429, 500, 502, 503, 504}
MAX_RETRY_AFTER_S = 60.0


def post_json(
    client: httpx.Client,
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str],
    sleep: Callable[[float], None] = time.sleep,
    backoff_s: float = 2.0,
) -> dict[str, Any]:
    last: str = ""
    for attempt in range(2):
        if attempt:
            sleep(wait)
        try:
            resp = client.post(url, json=body, headers=headers)
        except httpx.TransportError as exc:  # includes timeouts
            last, wait = f"{type(exc).__name__}: {exc}", backoff_s
            logger.warning("llm request failed (%s), retrying", last)
            continue
        if resp.status_code in RETRYABLE:
            last = f"HTTP {resp.status_code}: {resp.text[:200]}"
            wait = _retry_after(resp, backoff_s)
            logger.warning("llm request %s, retrying in %.1fs", last, wait)
            continue
        if resp.is_error:
            # never echo request headers: they carry the API key
            try:
                body = resp.json()
            except ValueError:
                body = resp.text
            raise LLMHTTPError(resp.status_code, body, f"HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            return resp.json()
        except ValueError as exc:
            raise LLMError(f"non-JSON response: {resp.text[:200]}") from exc
    raise LLMError(f"gave up after retry: {last}")


def _retry_after(resp: httpx.Response, default: float) -> float:
    try:
        return min(float(resp.headers.get("Retry-After", default)), MAX_RETRY_AFTER_S)
    except ValueError:
        return default
