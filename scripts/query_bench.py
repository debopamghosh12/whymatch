"""Fixed query bench: top-k per query in vector / text / hybrid modes, side by side.

python scripts/query_bench.py [-k 5] [--out evals/bench/<date>.md]

Writes markdown to evals/bench/YYYY-MM-DD.md (a same-day rerun gets a -HHMM suffix),
so runs can be diffed over time.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.db import get_connection  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.embeddings.job_text import embedding_tag  # noqa: E402
from app.retrieval.hybrid import (  # noqa: E402
    DEFAULT_CANDIDATES,
    DEFAULT_PER_COMPANY,
    DEFAULT_RRF_K,
    SearchFilters,
    SearchHit,
    hybrid_search,
    prepare_query,
)

TECH = ["engineering", "data_ml"]
BENCH: list[tuple[str, SearchFilters]] = [
    ("python backend intern india",
     SearchFilters(countries=["IN"], seniority=["intern", "entry"], include_stretch_roles=True,
                   functions=TECH)),
    ("react frontend remote",
     SearchFilters(countries=["IN"], remote_ok=True, remote_only=True, functions=TECH)),
    ("machine learning engineer bengaluru",
     SearchFilters(countries=["IN"], functions=TECH)),
]
MODES = ("vector", "text", "hybrid")


def _describe(filters: SearchFilters) -> str:
    defaults = asdict(SearchFilters())
    parts = [f"{k}={v}" for k, v in asdict(filters).items() if v != defaults[k]]
    return ", ".join(parts) or "none"


def _cell(hit: SearchHit | None, mode: str) -> str:
    if hit is None:
        return "-"
    title = hit.title if len(hit.title) <= 48 else hit.title[:47] + "…"
    where = hit.group_locations or hit.location or "?"
    where = where if len(where) <= 28 else where[:27] + "…"
    extra = ""
    if mode == "hybrid":
        extra = f" `t{hit.text_rank or '-'}/v{hit.vector_rank or '-'}`"
    return f"{title} — **{hit.company}** ({where}; {hit.seniority}){extra}".replace("|", "/")


def run(k: int) -> str:
    embedder = get_embedder()
    lines = [
        f"# Query bench {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"- embeddings: `{embedding_tag(embedder.model_name)}`",
        f"- candidates per arm: {DEFAULT_CANDIDATES}, RRF k={DEFAULT_RRF_K}, "
        f"max {DEFAULT_PER_COMPANY} per company, multi-location groups collapsed",
        "- hybrid cells show `t<text rank>/v<vector rank>` (- = not in that arm's top candidates)",
        "",
    ]
    with get_connection() as conn:
        active = conn.execute(
            "SELECT count(*) FROM jobs WHERE is_active AND duplicate_of IS NULL"
        ).fetchone()[0]
        lines.insert(3, f"- active non-repost jobs: {active}")
        for query, filters in BENCH:
            results = {m: hybrid_search(conn, embedder, query, filters, limit=k, mode=m) for m in MODES}
            lines += [
                f"## \"{query}\"",
                "",
                f"filters: {_describe(filters)}",
                "",
                f"searched as: semantic `{prepare_query(query, filters).semantic}`, "
                f"text `{prepare_query(query, filters).text_all}` "
                f"(must match `{prepare_query(query, filters).text_required}`)",
                "",
                "| # | vector only | text only | hybrid (RRF) |",
                "|---|---|---|---|",
            ]
            for i in range(k):
                row = [_cell(results[m][i] if i < len(results[m]) else None, m) for m in MODES]
                lines.append(f"| {i + 1} | " + " | ".join(row) + " |")
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    report = run(args.k)
    out = args.out
    if out is None:
        bench_dir = ROOT / "evals" / "bench"
        bench_dir.mkdir(parents=True, exist_ok=True)
        out = bench_dir / f"{datetime.now():%Y-%m-%d}.md"
        if out.exists():
            out = bench_dir / f"{datetime.now():%Y-%m-%d-%H%M}.md"
    out.write_text(report + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(report)
    print(f"\nsaved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
