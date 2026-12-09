"""Nightly run: ingest + embed, then queue a match request for every active user.

    python scripts/nightly.py [--skip-ingest] [--now]

Requests are queued with run_after = the next DELIVERY_TIME in DELIVERY_TIMEZONE
(default 08:00 Asia/Kolkata), so the worker sends them in the morning. --now queues
them for immediate processing (testing). Users who are paused, have no profile, or
already have a nightly request waiting are skipped.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.bot import queue, store  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.migrate import migrate  # noqa: E402


def next_delivery(now: datetime, at: str, tz: str) -> datetime:
    """The next `at` (HH:MM) in timezone `tz` after `now` (timezone-aware)."""
    hour, minute = (int(x) for x in at.split(":"))
    local = now.astimezone(ZoneInfo(tz))
    target = datetime.combine(local.date(), time(hour, minute), tzinfo=local.tzinfo)
    return target if target > local else target + timedelta(days=1)


def enqueue_nightly(conn, run_after: datetime) -> tuple[int, int]:
    """(queued, skipped) over all active users."""
    queued = skipped = 0
    for user_id in store.active_user_ids(conn):
        eq = queue.enqueue(conn, user_id, "nightly", run_after=run_after)
        queued += eq.created
        skipped += not eq.created
    return queued, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-ingest", action="store_true", help="only queue requests")
    parser.add_argument("--now", action="store_true", help="queue for immediate delivery, not the morning")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    migrate(settings.database_url)

    if not args.skip_ingest:
        from scripts.ingest import main as ingest_main  # ingest, then embeds new/changed jobs

        if ingest_main([]) != 0:
            logging.warning("ingest reported failing boards; queueing matches anyway")

    now = datetime.now().astimezone()
    run_after = now if args.now else next_delivery(now, settings.delivery_time, settings.delivery_timezone)
    with get_connection(settings.database_url, autocommit=True) as conn:
        queued, skipped = enqueue_nightly(conn, run_after)
    print(f"queued {queued} nightly request(s) for {run_after.isoformat(timespec='minutes')}"
          f" ({skipped} user(s) already had one waiting)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
