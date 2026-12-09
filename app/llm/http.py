"""POST JSON to a provider with a timeout and one retry on 429 / 5xx / transport errors.

A 429 for a *daily* quota (Groq "tokens per day (TPD)" / "requests per day (RPD)", Gemini
"...PerDay..." quota ids) is not retried: it raises LLMQuotaExhausted at once, and the full
provider error is logged (it says which limit, how much is used, and when to try again)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

import re

from app.llm.base import LLMError, LLMHTTPError, LLMQuotaExhausted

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
        if resp.status_code == 429 and is_daily_quota(resp.text):
            hint = quota_retry_after(resp)
            logger.warning("llm daily quota exhausted (HTTP 429), not retrying. Full provider error: %s",
                           resp.text)
            try:
                parsed = resp.json()
            except ValueError:
                parsed = resp.text
            raise LLMQuotaExhausted(429, parsed, f"daily quota exhausted: {_message(parsed)[:300]}",
                                    retry_after_s=hint)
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


_DAILY = re.compile(r"per day|\(TPD\)|\(RPD\)|PerDay", re.I)
_TRY_AGAIN = re.compile(r"try again in\s+(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?", re.I)
_RETRY_DELAY = re.compile(r'"retryDelay"\s*:\s*"([\d.]+)s"')


def is_daily_quota(text: str) -> bool:
    """A 429 about a per-day limit (not the per-minute ones, which a short wait fixes)."""
    return bool(_DAILY.search(text or ""))


def quota_retry_after(resp: httpx.Response) -> float | None:
    """Seconds until the quota frees up, from Groq's "try again in 1h2m3.5s", Gemini's
    retryDelay, or the Retry-After header; the largest hint wins."""
    hints: list[float] = []
    m = _TRY_AGAIN.search(resp.text or "")
    if m and any(m.groups()):
        h, mins, secs = m.groups()
        hints.append(int(h or 0) * 3600 + int(mins or 0) * 60 + float(secs or 0))
    m = _RETRY_DELAY.search(resp.text or "")
    if m:
        hints.append(float(m.group(1)))
    try:
        hints.append(float(resp.headers["retry-after"]))
    except (KeyError, ValueError):
        pass
    return max(hints) if hints else None


def _message(body: object) -> str:
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
    return str(body)
