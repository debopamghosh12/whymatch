"""Hit every board in config/companies.txt and print job counts.

python scripts/check_boards.py [--prune] [--delay 0.5] [--min-in-entry N]

--prune removes boards that return HTTP 404 from the file. Other errors are
reported but kept (they may be transient). With --min-in-entry N, --prune also
removes boards with fewer than N intern/entry engineering or data/ML jobs in India
(classified exactly as the ingest does: app/ingest/seniority.py, job_function.py).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingest.job_function import job_function  # noqa: E402
from app.ingest.normalize import is_engineering_role  # noqa: E402
from app.ingest.seniority import classify  # noqa: E402
from app.ingest.sources import (  # noqa: E402
    DEFAULT_BOARDS_FILE,
    BoardNotFound,
    HttpFetcher,
    build_source,
    load_boards,
    make_client,
    remove_boards,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards-file", type=Path, default=DEFAULT_BOARDS_FILE)
    parser.add_argument("--prune", action="store_true", help="remove 404 boards from the file")
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--min-in-eng", type=int, metavar="N",
                        help="also list boards with at least N engineering jobs in India")
    parser.add_argument("--min-in-entry", type=int, metavar="N",
                        help="list (and with --prune remove) boards below N IN intern/entry tech jobs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    specs = load_boards(args.boards_file)
    width = max(len(s.name) for s in specs)
    not_found: set[str] = set()
    failed: set[str] = set()
    totals: Counter[str] = Counter()
    in_eng: dict[str, int] = {}
    in_entry: dict[str, int] = {}

    with make_client() as client:
        fetcher = HttpFetcher(client)
        for i, spec in enumerate(specs):
            if i:
                time.sleep(args.delay)
            try:
                jobs = build_source(spec, fetcher).fetch()
            except BoardNotFound:
                not_found.add(spec.name)
                print(f"  404   {spec.name:<{width}}")
                continue
            except Exception as exc:
                failed.add(spec.name)
                print(f"  ERROR {spec.name:<{width}}  {type(exc).__name__}: {exc}")
                continue
            remote = sum(j.is_remote for j in jobs)
            india = [j for j in jobs if j.country == "IN"]
            india_eng = sum(is_engineering_role(j.title) for j in india)
            entry = sum(
                classify(j.title, j.description)[0] in ("intern", "entry")
                and job_function(j.title, j.department) in ("engineering", "data_ml")
                for j in india
            )
            totals.update(jobs=len(jobs), remote=remote, india=len(india), india_eng=india_eng,
                          india_entry=entry)
            in_eng[spec.name] = india_eng
            in_entry[spec.name] = entry
            print(f"  ok    {spec.name:<{width}}  {len(jobs):>5} jobs  {remote:>4} remote  "
                  f"{len(india):>4} IN  {india_eng:>4} IN-eng  {entry:>3} IN-entry", flush=True)

    ok = len(specs) - len(not_found) - len(failed)
    print(f"\n{ok} ok, {len(not_found)} not found, {len(failed)} errors; {totals['jobs']} jobs "
          f"({totals['remote']} remote, {totals['india']} IN, {totals['india_eng']} IN engineering)")
    if args.min_in_eng is not None:
        keep = sorted(n for n, c in in_eng.items() if c >= args.min_in_eng)
        print(f"boards with >= {args.min_in_eng} IN engineering jobs ({len(keep)}): {', '.join(keep)}")
    below: set[str] = set()
    if args.min_in_entry is not None:
        below = {n for n, c in in_entry.items() if c < args.min_in_entry}
        keep = sorted(set(in_entry) - below)
        print(f"boards with >= {args.min_in_entry} IN intern/entry tech jobs ({len(keep)}): {', '.join(keep)}")
        if args.prune and below:
            removed = remove_boards(args.boards_file, below)
            print(f"pruned {removed} board(s) below the entry threshold from {args.boards_file}")
    if not_found:
        print("404:", ", ".join(sorted(not_found)))
        if args.prune:
            removed = remove_boards(args.boards_file, not_found)
            print(f"pruned {removed} line(s) from {args.boards_file}")
    return 0 if not (not_found or failed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
