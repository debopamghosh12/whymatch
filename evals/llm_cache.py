"""Every LLM call the evals make goes through here, so re-running evals costs no quota.

CachingLLM wraps a real client. Its key is (model tag, schema, sample index, prompt). A hit
returns the stored reply (and its original tokens/latency, so reports stay comparable); a
miss calls the real client and stores the reply. `offline=True` never calls a provider: a
miss raises OfflineCacheMiss (CI replays a committed cache). `sample` separates repeated
runs of the same prompt (stability runs). Invalid-JSON failures are cached too, so a replay
loses the same jobs the original run lost. Quota errors are not cached.

The candidate snapshot (snapshot.json.gz) freezes what retrieval returned and the job
texts the re-ranker saw, so prompts (and therefore cache keys) don't change when the
nightly ingest edits the jobs table.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from app.llm.base import CallRecord, LLMAbort, LLMOutputError, LLMQuotaExhausted, T
from app.matching.engine import Candidate
from app.retrieval.hybrid import SearchHit
from evals.common import CACHE

LLM_CACHE = CACHE / "llm.jsonl"
SNAPSHOT = CACHE / "snapshot.json.gz"


class OfflineCacheMiss(LLMAbort):
    """No cached reply in offline mode: the engine stops the profile at once (no per-job fallback)."""


class ResponseStore:
    def __init__(self, path: Path = LLM_CACHE) -> None:
        self.path = path
        self.entries: dict[str, dict[str, Any]] = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.entries[row["key"]] = row

    def get(self, key: str) -> dict[str, Any] | None:
        return self.entries.get(key)

    def put(self, row: dict[str, Any]) -> None:
        self.entries[row["key"]] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def cache_key(tag: str, schema: str, sample: int, prompt: str) -> str:
    return hashlib.sha256(json.dumps([tag, schema, sample, prompt]).encode()).hexdigest()


@dataclass
class CachingLLM:
    tag: str  # "provider:model" plus sampling settings, e.g. "groq:openai/gpt-oss-20b@t0.0/s42"
    model: str
    store: ResponseStore
    inner: Any = None  # the real client; None (or offline) = replay only
    offline: bool = False
    sample: int = 0
    calls: list[CallRecord] = field(default_factory=list)
    hits: int = 0
    misses: int = 0
    offline_misses: int = 0

    def has(self, prompt: str, schema_name: str) -> bool:
        return self.store.get(cache_key(self.tag, schema_name, self.sample, prompt)) is not None

    @property
    def model_name(self) -> str:
        return self.model

    @property
    def last_model(self) -> str:
        return self.model

    def generate_json(self, prompt: str, schema: type[T]) -> T:
        key = cache_key(self.tag, schema.__name__, self.sample, prompt)
        row = self.store.get(key)
        if row is not None:
            self.hits += 1
            self.calls.append(CallRecord(self.model, row.get("prompt_tokens"), row.get("completion_tokens"),
                                         row.get("latency_ms", 0), ok="output" in row, provider="cache"))
            if "output" not in row:
                raise LLMOutputError(f"(cached) {row.get('error', 'invalid output')}")
            return schema.model_validate_json(row["output"])
        if self.offline or self.inner is None:
            self.offline_misses += 1
            raise OfflineCacheMiss(f"offline: no cached {schema.__name__} reply for {self.tag} (sample {self.sample})")
        self.misses += 1
        before = len(getattr(self.inner, "calls", []))
        entry: dict[str, Any] = {"key": key, "tag": self.tag, "schema": schema.__name__, "sample": self.sample,
                                 "ts": round(time.time(), 1)}
        try:
            out = self.inner.generate_json(prompt, schema)
            entry["output"] = out.model_dump_json()
        except LLMQuotaExhausted:
            raise  # not cached: it says nothing about the prompt
        except LLMOutputError as exc:
            entry["error"] = str(exc)[:300]
            out = None
        finally:
            new = getattr(self.inner, "calls", [])[before:]
            self.calls.extend(new)
        entry["prompt_tokens"] = sum(c.prompt_tokens or 0 for c in new)
        entry["completion_tokens"] = sum(c.completion_tokens or 0 for c in new)
        entry["latency_ms"] = sum(c.latency_ms for c in new)
        self.store.put(entry)
        if out is None:
            raise LLMOutputError(entry["error"])
        return out


# --- frozen candidates --------------------------------------------------------------------------------

def hit_to_json(h: SearchHit) -> dict[str, Any]:
    d = asdict(h)
    d["posted_at"] = h.posted_at.isoformat() if h.posted_at else None
    return d


def hit_from_json(d: dict[str, Any]) -> SearchHit:
    d = dict(d)
    d["posted_at"] = datetime.fromisoformat(d["posted_at"]) if d.get("posted_at") else None
    return SearchHit(**d)


def candidate_to_json(c: Candidate) -> dict[str, Any]:
    return {"hit": hit_to_json(c.hit), "description": c.description, "content_hash": c.content_hash}


def candidate_from_json(d: dict[str, Any]) -> Candidate:
    return Candidate(hit_from_json(d["hit"]), d["description"], d["content_hash"])


def load_snapshot(path: Path = SNAPSHOT) -> dict[str, Any]:
    if not path.exists():
        return {"profiles": {}}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def save_snapshot(snapshot: dict[str, Any], path: Path = SNAPSHOT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False)
