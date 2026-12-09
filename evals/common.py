"""Files of the eval harness and how to read / append them.

evals/profiles.jsonl       {"id", "split": "dev"|"test", "profile": {...}}  (dev: tune on it; test: final numbers only)
evals/pool.jsonl           one line per (profile, job) to label: the union of the top POOL_K of vector, text
                           and hybrid search, a snapshot of the job as it was shown, and a fixed labelling order
evals/labels.jsonl         {"profile_id", "job_id", "label": 0|1|2|null (skip), "ts"}; append-only,
                           the last line for a (profile, job) wins; undo removes the last line
evals/reasons_to_label.jsonl / reason_labels.jsonl   the reason sample and your verdicts on it
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.profile import Profile

EVALS = Path(__file__).resolve().parent
PROFILES = EVALS / "profiles.jsonl"
POOL = EVALS / "pool.jsonl"
LABELS = EVALS / "labels.jsonl"
REASONS_TO_LABEL = EVALS / "reasons_to_label.jsonl"
REASON_LABELS = EVALS / "reason_labels.jsonl"
RESULTS = EVALS / "results"
CACHE = EVALS / "cache"

SPLITS = ("dev", "test")


@dataclass(frozen=True)
class EvalProfile:
    id: str
    split: str
    profile: Profile


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_profiles(path: Path = PROFILES, split: str | None = None) -> list[EvalProfile]:
    out = []
    for row in read_jsonl(path):
        if row["split"] not in SPLITS:
            raise ValueError(f"profile {row['id']}: split must be one of {SPLITS}")
        if split in (None, "all") or row["split"] == split:
            out.append(EvalProfile(row["id"], row["split"], Profile.model_validate(row["profile"])))
    return out


# --- job labels ------------------------------------------------------------------------------------

def current_labels(path: Path = LABELS) -> dict[tuple[str, int], int | None]:
    """(profile_id, job_id) -> 0/1/2, or None when skipped. The last line wins."""
    out: dict[tuple[str, int], int | None] = {}
    for row in read_jsonl(path):
        out[(row["profile_id"], int(row["job_id"]))] = row["label"]
    return out


def add_label(profile_id: str, job_id: int, label: int | None, path: Path = LABELS) -> None:
    if label not in (0, 1, 2, None):
        raise ValueError("label must be 0, 1, 2 or None (skip)")
    append_jsonl(path, {"profile_id": profile_id, "job_id": int(job_id), "label": label, "ts": round(time.time(), 1)})


def undo_last(path: Path = LABELS) -> dict[str, Any] | None:
    """Remove the last line (the most recent label or skip); returns it."""
    rows = read_jsonl(path)
    if not rows:
        return None
    last = rows.pop()
    write_jsonl(path, rows)
    return last


def next_item(items: list[dict[str, Any]], labels: dict[tuple[str, int], int | None]) -> dict[str, Any] | None:
    """First item never seen, in `items` order; then skipped ones (in order); None when all are labelled."""
    skipped = None
    for it in items:
        key = (it["profile_id"], int(it["job_id"]))
        if key not in labels:
            return it
        if labels[key] is None and skipped is None:
            skipped = it
    return skipped


def labelled_count(items: list[dict[str, Any]], labels: dict[tuple[str, int], int | None]) -> int:
    return sum(labels.get((it["profile_id"], int(it["job_id"]))) is not None for it in items)


def labelling_queue(pool: list[dict[str, Any]], profiles: list[EvalProfile], scope: str = "dev-first"
                    ) -> list[dict[str, Any]]:
    """Pool items in labelling order: dev profiles first (then test), each profile's jobs in its
    shuffled `order`. scope: dev-first | dev | test."""
    split_of = {p.id: p.split for p in profiles}
    rank = {p.id: i for i, p in enumerate(profiles)}
    wanted = {"dev-first": ("dev", "test"), "dev": ("dev",), "test": ("test",)}[scope]
    items = [it for it in pool if split_of.get(it["profile_id"]) in wanted]
    return sorted(items, key=lambda it: (wanted.index(split_of[it["profile_id"]]), rank[it["profile_id"]], it["order"]))


def graded(labels: dict[tuple[str, int], int | None], profile_id: str) -> dict[int, int]:
    """job_id -> grade (0/1/2) for one profile; skipped jobs are left out."""
    return {j: g for (p, j), g in labels.items() if p == profile_id and g is not None}


# --- reason labels -----------------------------------------------------------------------------------

def current_reason_labels(path: Path = REASON_LABELS) -> dict[str, dict[str, str]]:
    """reason_id -> {"supports": yes|partial|no, "relevant": yes|no}. The last line wins."""
    out: dict[str, dict[str, str]] = {}
    for row in read_jsonl(path):
        out[row["reason_id"]] = {"supports": row["supports"], "relevant": row["relevant"]}
    return out


def add_reason_label(reason_id: str, supports: str, relevant: str, path: Path = REASON_LABELS) -> None:
    if supports not in ("yes", "partial", "no") or relevant not in ("yes", "no"):
        raise ValueError("supports: yes|partial|no, relevant: yes|no")
    append_jsonl(path, {"reason_id": reason_id, "supports": supports, "relevant": relevant,
                        "ts": round(time.time(), 1)})
