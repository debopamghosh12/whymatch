"""Recompute derived fields on existing rows without fetching anything.

python scripts/backfill.py

- applies pending migrations
- fills jobs.country from location text where NULL (the next ingest refines it
  with ATS-provided countries for Lever/Ashby)
- recomputes multi-location groups, reposts and ghost scores for every row
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.ingest.pipeline import backfill_countries, refresh_derived  # noqa: E402
from app.migrate import migrate  # noqa: E402


def main() -> int:
    dsn = get_settings().database_url
    applied = migrate(dsn)
    if applied:
        print(f"applied migrations: {', '.join(applied)}")
    with get_connection(dsn, autocommit=True) as conn:
        countries = backfill_countries(conn)
        stats = refresh_derived(conn)
    print(f"country set on {countries} row(s)")
    print(f"seniority/years/function/regions updated on {stats.classified} row(s)")
    print(f"company display names updated on {stats.renamed} row(s)")
    print(f"newly grouped {stats.new_grouped}, newly marked reposts {stats.new_reposts}")
    print(f"ghost re-scored {stats.ghost_rescored}, active with ghost>0: {stats.ghost_flagged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
