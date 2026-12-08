"""Run an ingest: python scripts/ingest.py [--source greenhouse|lever|ashby] [--limit-boards N]"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.ingest.pipeline import run_ingest  # noqa: E402
from app.ingest.sources import (  # noqa: E402
    DEFAULT_BOARDS_FILE,
    SOURCE_TYPES,
    HttpFetcher,
    build_source,
    load_boards,
    make_client,
)
from app.embeddings import get_embedder  # noqa: E402
from app.migrate import migrate  # noqa: E402
from scripts.embed import run_embed  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest jobs from configured boards.")
    parser.add_argument("--source", choices=sorted(SOURCE_TYPES), help="only boards of this ATS")
    parser.add_argument("--limit-boards", type=int, metavar="N", help="only the first N boards")
    parser.add_argument("--boards-file", type=Path, default=DEFAULT_BOARDS_FILE)
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between boards (default 1)")
    parser.add_argument("--skip-embed", action="store_true", help="don't embed new/changed jobs afterwards")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    specs = load_boards(args.boards_file)
    if args.source:
        specs = [s for s in specs if s.kind == args.source]
    if args.limit_boards is not None:
        specs = specs[: args.limit_boards]
    if not specs:
        print("no boards selected", file=sys.stderr)
        return 1

    dsn = get_settings().database_url
    applied = migrate(dsn)
    if applied:
        print(f"applied migrations: {', '.join(applied)}")

    print(f"ingesting {len(specs)} board(s)...")
    with make_client() as client, get_connection(dsn, autocommit=True) as conn:
        fetcher = HttpFetcher(client)
        sources = [build_source(s, fetcher) for s in specs]
        summary = run_ingest(conn, sources, delay_s=args.delay)

    width = max(len(b.name) for b in summary.boards)
    print()
    for b in summary.boards:
        status = "ok  " if b.ok else "FAIL"
        detail = (
            f"fetched={b.fetched:<5} new={b.inserted:<5} upd={b.updated:<5} deact={b.deactivated}"
            if b.ok else b.error
        )
        print(f"  {status} {b.name:<{width}}  {detail}")

    print(f"\nrun #{summary.run_id}")
    print(f"  boards      ok={summary.boards_ok} failed={summary.boards_failed}")
    print(f"  fetched     {summary.fetched}")
    print(f"  inserted    {summary.inserted}")
    print(f"  updated     {summary.updated}")
    print(f"  unchanged   {summary.unchanged}")
    print(f"  deactivated {summary.deactivated}")
    print(f"  duplicates  {summary.duplicates}  (newly marked reposts)")
    print(f"  grouped     {summary.grouped}  (newly linked multi-location)")
    print(f"  ghost>0     {summary.ghost_flagged}")
    if summary.errors:
        print("\nerrors:")
        for err in summary.errors:
            print(f"  - {err}")

    if not args.skip_embed:
        print("\nembedding new/changed jobs...")
        stats = run_embed(dsn, get_embedder())
        with get_connection(dsn, autocommit=True) as conn:
            conn.execute("UPDATE ingest_runs SET embedded = %s WHERE id = %s",
                         (stats.embedded, summary.run_id))
    return 0 if summary.boards_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
