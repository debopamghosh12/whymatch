"""Daily limits per model, for usage reports and capacity estimates.

Groq: base limits from console.groq.com/docs/rate-limits (8K TPM, 1K RPD, 200K TPD for the
gpt-oss and qwen models; 200K TPD matches the 429 we got on gpt-oss-120b). Groq doesn't say
whether "per day" is a rolling 24h window, so reports use the last 24h. Your org's real
limits are at console.groq.com/settings/limits.
Gemini: the public page has no free-tier numbers for Flash models (see AI Studio); RPD
resets at midnight Pacific. Unknown limits are None.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DailyLimit:
    tokens: int | None
    requests: int | None


DAILY_LIMITS: dict[str, DailyLimit] = {
    "openai/gpt-oss-120b": DailyLimit(200_000, 1_000),
    "openai/gpt-oss-20b": DailyLimit(200_000, 1_000),
    "qwen/qwen3.8-27b": DailyLimit(200_000, 1_000),
}


def daily_limit(model: str) -> DailyLimit:
    return DAILY_LIMITS.get(model, DailyLimit(None, None))
