"""Build the label pool: python -m evals.build_pool [--k 15] [--rebuild]

Per profile: the union of the top k of vector-only, text-only and hybrid search (same hard
filters for all three), deduplicated by job group, so labels aren't biased toward one
method. Each job is stored as shown to the labeller (title, company, location, level,
description) with a fixed shuffled `order`: no method ranks or scores are shown while
labelling. Existing profiles are kept as they are (labels stay valid); --rebuild redoes all.

Needs DATABASE_URL and the embedding model (EMBED_BACKEND=local); no LLM calls.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.display import display_title  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.matching.engine import trim_description  # noqa: E402
from app.retrieval.hybrid import hybrid_search  # noqa: E402
from evals.common import POOL, load_profiles, read_jsonl, write_jsonl  # noqa: E402

POOL_K = 15
METHODS = ("vector", "text", "hybrid")
DESCRIPTION_CHARS = 4000


def union_pool(rankings: dict[str, list[tuple[int, int]]], k: int = POOL_K) -> list[dict]:
    """rankings: method -> [(job_id, group_key)] best first. Returns one entry per group:
    {"job_id", "sources": {method: rank}}, in first-seen order (method order, then rank)."""
    by_group: dict[int, dict] = {}
    for method in METHODS:
        for rank, (job_id, group) in enumerate(rankings.get(method, [])[:k], start=1):
            entry = by_group.setdefault(group, {"job_id": job_id, "sources": {}})
            entry["sources"].setdefault(method, rank)
    return list(by_group.values())


def _snapshot(conn, job_ids: list[int]) -> dict[int, dict]:
    rows = conn.execute(
        """SELECT j.id, j.title, COALESCE(j.company_display, j.company), j.location, j.is_remote, j.seniority,
                  j.min_years_exp, j.country, j.description, j.content_hash, j.url
           FROM jobs j WHERE j.id = ANY(%s)""", (job_ids,)).fetchall()
    out = {}
    for jid, title, company, location, remote, seniority, years, country, desc, chash, url in rows:
        level = (seniority or "unknown") + (f", asks {years}+ years" if years is not None else "")
        out[jid] = {"title": display_title(title, location, country), "company": company,
                    "location": (location or "not stated") + (" (remote)" if remote else ""),
                    "level": level, "description": trim_description(desc or "", DESCRIPTION_CHARS),
                    "content_hash": chash, "url": url}
    return out


def build(conn, embedder, profiles, k: int = POOL_K) -> list[dict]:
    rows = []
    for ep in profiles:
        p = ep.profile
        filters = p.search_filters()
        rankings = {}
        for method in METHODS:
            hits = hybrid_search(conn, embedder, p.query_text(), filters, limit=k, mode=method)
            ids = [h.id for h in hits]
            groups = dict(conn.execute("SELECT id, COALESCE(group_id, id) FROM jobs WHERE id = ANY(%s)",
                                       (ids,)).fetchall())
            rankings[method] = [(i, groups.get(i, i)) for i in ids]
        entries = union_pool(rankings, k)
        snap = _snapshot(conn, [e["job_id"] for e in entries])
        order = list(range(len(entries)))
        random.Random(f"whymatch-eval-{ep.id}").shuffle(order)
        for e, o in zip(entries, order):
            rows.append({"profile_id": ep.id, "job_id": e["job_id"], "order": o, "sources": e["sources"],
                         **snap[e["job_id"]]})
        print(f"{ep.id} ({ep.split}): {len(entries):2} jobs to label "
              f"(vector {len(rankings['vector'])}, text {len(rankings['text'])}, hybrid {len(rankings['hybrid'])})")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=POOL_K)
    parser.add_argument("--rebuild", action="store_true", help="rebuild every profile (labels may no longer apply)")
    args = parser.parse_args(argv)
    settings = get_settings()
    existing = [] if args.rebuild else read_jsonl(POOL)
    done = {r["profile_id"] for r in existing}
    todo = [p for p in load_profiles() if p.id not in done]
    if not todo:
        print(f"pool already has every profile ({len(existing)} jobs); use --rebuild to redo it")
        return 0
    with get_connection(settings.database_url) as conn:
        rows = build(conn, get_embedder(settings), todo, args.k)
    write_jsonl(POOL, existing + rows)
    all_rows = existing + rows
    split = {p.id: p.split for p in load_profiles()}
    for s in ("dev", "test"):
        print(f"{s}: {sum(split[r['profile_id']] == s for r in all_rows)} jobs to label")
    print(f"total: {len(all_rows)} -> {POOL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
