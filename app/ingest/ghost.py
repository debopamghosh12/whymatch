"""Ghost-job heuristics. All weights and thresholds live here."""

from __future__ import annotations

from datetime import datetime

STALE_AFTER_DAYS = 60
MIN_DESCRIPTION_CHARS = 300

GHOST_WEIGHTS = {
    "stale": 0.40,              # posted more than STALE_AFTER_DAYS ago
    "repost": 0.35,             # same content as an older listing
    "short_description": 0.25,  # description under MIN_DESCRIPTION_CHARS
}
assert abs(sum(GHOST_WEIGHTS.values()) - 1.0) < 1e-9, "ghost weights must sum to 1"


def score_ghost(
    *,
    posted_at: datetime | None,
    now: datetime,
    duplicate_of: int | None,
    description_chars: int,
) -> tuple[float, list[str]]:
    """Return (score in [0, 1], human-readable reasons)."""
    score = 0.0
    reasons: list[str] = []

    if posted_at is not None:
        age_days = (now - posted_at).days
        if age_days > STALE_AFTER_DAYS:
            score += GHOST_WEIGHTS["stale"]
            reasons.append(f"posted {age_days} days ago (over {STALE_AFTER_DAYS})")

    if duplicate_of is not None:
        score += GHOST_WEIGHTS["repost"]
        reasons.append(f"repost of earlier listing (job {duplicate_of})")

    if description_chars < MIN_DESCRIPTION_CHARS:
        score += GHOST_WEIGHTS["short_description"]
        reasons.append(f"short description ({description_chars} chars, under {MIN_DESCRIPTION_CHARS})")

    return round(min(score, 1.0), 4), reasons
