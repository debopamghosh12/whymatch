"""How deep does re-ranking need to go? python scripts/rerank_depth.py

For every past match run: at which retrieval position (after dealbreakers and near-duplicate
collapse, i.e. the order the rerank_n cut is taken from) did each job in the final top 3 sit?
Runs since rerank_v4 store that order (stats.pool_ids). For older runs it is rebuilt by
re-running retrieval for the run's profile (demo profiles, plus stored bot profiles matched
by profile_hash) against today's jobs, excluding what the user had been sent before that run.
Rebuilt orders are approximate (jobs ingested since can shift positions); runs whose profile
can't be found are skipped.

Needs DATABASE_URL and the embedding model (EMBED_BACKEND=local); no LLM calls.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.matching.engine import MatchStats, build_pool  # noqa: E402
from app.profile import Profile  # noqa: E402
from match_demo import PROFILES  # noqa: E402

BUCKETS = ((1, 5), (6, 12), (13, 20), (21, 30))


def bucket(pos: int | None) -> str:
    if pos is None:
        return "not in pool now"
    for lo, hi in BUCKETS:
        if lo <= pos <= hi:
            return f"{lo}-{hi}"
    return ">30"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cut", type=int, default=12, help="the rerank_n being justified")
    args = parser.parse_args(argv)
    settings = get_settings()
    embedder = get_embedder(settings)
    with get_connection(settings.database_url, autocommit=True) as conn:
        profiles: dict[str, tuple[Profile, int | None]] = {p.profile_hash(): (p, None) for p in PROFILES}
        for user_id, raw in conn.execute("SELECT user_id, profile FROM profiles").fetchall():
            p = Profile.model_validate(raw)
            profiles[p.profile_hash()] = (p, user_id)
        runs = conn.execute(
            "SELECT id, profile_hash, prompt_version, job_ids, stats FROM match_runs ORDER BY id").fetchall()

        tally: Counter[str] = Counter()
        rows = []
        deep_wins = []
        for run_id, phash, version, job_ids, stats in runs:
            stored = (stats or {}).get("pool_ids")
            if stored:
                pool_ids, source = stored, "stored"
            elif phash in profiles:
                profile, user_id = profiles[phash]
                exclude = None
                if user_id is not None:
                    exclude = [r[0] for r in conn.execute(
                        """SELECT d.job_id FROM delivered_matches d JOIN match_requests r ON r.id = d.request_id
                           WHERE d.user_id = %s AND r.run_id < %s""", (user_id, run_id)).fetchall()]
                pool_ids = [c.id for c in build_pool(conn, embedder, profile, MatchStats(), exclude_job_ids=exclude)]
                source = "rebuilt"
            else:
                rows.append(f"  #{run_id:<3} {version:10} skipped (profile not found)")
                continue
            positions = [pool_ids.index(j) + 1 if j in pool_ids else None for j in job_ids]
            for j, pos in zip(job_ids, positions):
                tally[bucket(pos)] += 1
                if pos is not None and pos > args.cut:
                    deep_wins.append((run_id, j, pos))
            rows.append(f"  #{run_id:<3} {version:10} {source:8} top-3 positions: "
                        + ", ".join("?" if p is None else str(p) for p in positions))

    total = sum(tally.values())
    print(f"Final top-3 jobs by retrieval position ({len(rows)} runs, {total} shown jobs)")
    print("\n".join(rows))
    print()
    for label in [f"{lo}-{hi}" for lo, hi in BUCKETS] + [">30", "not in pool now"]:
        if tally[label]:
            print(f"  positions {label:16} {tally[label]:3}  ({tally[label] / total:.0%})")
    print(f"\nShown jobs that ranked below {args.cut} in retrieval: {len(deep_wins)} of {total}")
    for run_id, job_id, pos in deep_wins:
        print(f"  run #{run_id}: job {job_id} at position {pos}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
