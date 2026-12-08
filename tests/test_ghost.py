from datetime import UTC, datetime, timedelta

import pytest

from app.ingest.ghost import GHOST_WEIGHTS, MIN_DESCRIPTION_CHARS, STALE_AFTER_DAYS, score_ghost

NOW = datetime(2026, 12, 8, tzinfo=UTC)


def _score(days_old=1, duplicate_of=None, chars=1000, posted=True):
    return score_ghost(
        posted_at=NOW - timedelta(days=days_old) if posted else None,
        now=NOW,
        duplicate_of=duplicate_of,
        description_chars=chars,
    )


def test_clean_job_scores_zero():
    assert _score() == (0.0, [])


def test_unknown_posted_date_is_not_stale():
    assert _score(posted=False) == (0.0, [])


def test_stale_threshold_is_strict():
    assert _score(days_old=STALE_AFTER_DAYS)[0] == 0.0
    score, reasons = _score(days_old=STALE_AFTER_DAYS + 1)
    assert score == GHOST_WEIGHTS["stale"]
    assert reasons == [f"posted {STALE_AFTER_DAYS + 1} days ago (over {STALE_AFTER_DAYS})"]


def test_repost():
    score, reasons = _score(duplicate_of=42)
    assert score == GHOST_WEIGHTS["repost"]
    assert reasons == ["repost of earlier listing (job 42)"]


def test_short_description():
    assert _score(chars=MIN_DESCRIPTION_CHARS)[0] == 0.0
    score, reasons = _score(chars=120)
    assert score == GHOST_WEIGHTS["short_description"]
    assert reasons == [f"short description (120 chars, under {MIN_DESCRIPTION_CHARS})"]


def test_all_signals_cap_at_one():
    score, reasons = _score(days_old=200, duplicate_of=1, chars=10)
    assert score == pytest.approx(1.0)
    assert len(reasons) == 3


def test_scores_stay_in_unit_interval():
    for days in (0, 61, 400):
        for dup in (None, 7):
            for chars in (0, 299, 300, 5000):
                score, _ = _score(days_old=days, duplicate_of=dup, chars=chars)
                assert 0.0 <= score <= 1.0
