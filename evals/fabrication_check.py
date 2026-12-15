"""Fabricated-quote rate per prompt version, from the offline LLM cache only (no API calls).

    python -m evals.fabrication_check [--out evals/results/fabrication_check.md]

The cache (evals/cache/llm.jsonl) stores a hash of each prompt, not the prompt version. So for every
version in PROMPT_SPECS, every cached re-rank model tag, and every profile, this script rebuilds the
prompts the eval would send and attributes each cache row it hits to that version:
  - first-pass batches: build_prompt over the first rerank_n candidates in batches of 5;
  - re-asks: rank_pool is replayed offline (use_cache=False, like evals.run) and every key it reads
    is recorded.
Cache rows that no version reproduces are reported as unattributed.

Per version, over every attributed RerankBatch reply (first pass and re-asks):
  fabricated  = quotes that fail both the exact and the fuzzy (>= FUZZY_MIN) match in the full job
                description, before the boilerplate/heading/duplicate/profile_match filters
  too_short   = quotes under MIN_QUOTE_WORDS (never searched for; listed separately)
  full pass   = kept / proposed with ground_reasons (the "grounding (all)" metric in evals.run),
                recomputed per reply here, and also as the engine reports it on replayed profiles.
Not-found quotes are broken down by the prompt metadata they copy (classify_not_found).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.matching.engine import (  # noqa: E402
    PROMPT_SPECS, MatchStats, _level, _where, build_prompt, load_prompt, rank_pool,
)
from app.matching.grounding import FUZZY_MIN, GroundingStats, JobText, ground_reasons, normalize_text  # noqa: E402
from app.retrieval.hybrid import SearchHit  # noqa: E402
from app.matching.schemas import RerankBatch  # noqa: E402
from app.llm.base import LLMAbort, LLMError  # noqa: E402
from evals.common import RESULTS, load_profiles  # noqa: E402
from evals.llm_cache import CachingLLM, ResponseStore, cache_key, candidate_from_json, load_snapshot  # noqa: E402

BATCH_SIZE = 5
RERANK_NS = (12, 16)  # evals.run default, and the nightly depth, in case a run used it
ESTIMATE_VERSIONS = ("rerank_v1", "rerank_v4")  # the comparison the estimate section prices
GROQ_DAILY_TOKENS = 200_000  # openai/gpt-oss-20b free tier, app/llm/quotas.py

# Not-found quotes, by what they copy. The first four are the job metadata v1 prints as header lines
# ("Title:", "Company:", "Location:", "Detected level:", engine._job_block) and v2+ puts in tag attributes.
NOT_FOUND_CATEGORIES = ("location", "detected level / years", "title", "company", "other")
METADATA_CATEGORIES = NOT_FOUND_CATEGORIES[:4]
METADATA_SIMILARITY = 0.8  # quote vs the metadata value, on normalised text
_YEARS_ONLY = re.compile(r"(\w+, )?asks \d+\+? years")


def _like(quote_norm: str, value: str) -> bool:
    v = normalize_text(value)
    return bool(v) and (quote_norm == v or quote_norm in v or v in quote_norm
                        or SequenceMatcher(None, quote_norm, v, autojunk=False).ratio() >= METADATA_SIMILARITY)


def classify_not_found(quote: str, hit: SearchHit) -> str:
    """Which piece of prompt metadata a not-found quote copies, or "other"."""
    raw, q = quote.strip().lower(), normalize_text(quote)
    if raw.startswith("title:") or _like(q, hit.title):
        return "title"
    if raw.startswith("company:") or (len(q.split()) <= 4 and _like(q, hit.company)):
        return "company"
    if raw.startswith("location:") or _like(q, _where(hit)):
        return "location"
    if raw.startswith("detected level") or _like(q, _level(hit)) or _YEARS_ONLY.fullmatch(raw):
        return "detected level / years"
    return "other"


class RecordingStore(ResponseStore):
    """A read-only store that remembers which keys were read."""

    def __init__(self, base: ResponseStore) -> None:  # noqa: D107 (no super: reuse the loaded entries)
        self.path = base.path
        self.entries = base.entries
        self.read: set[str] = set()

    def get(self, key: str):
        row = self.entries.get(key)
        if row is not None:
            self.read.add(key)
        return row

    def put(self, row):  # never write
        raise RuntimeError("fabrication_check is read-only")


@dataclass
class VersionStats:
    profiles: set[str] = field(default_factory=set)
    jobs: set[tuple[str, int]] = field(default_factory=set)
    replies: int = 0
    first_pass_replies: int = 0
    proposed: int = 0
    exact: int = 0
    fuzzy: int = 0
    not_found: int = 0
    too_short: int = 0
    grounding: GroundingStats = field(default_factory=GroundingStats)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    fp_prompt_tokens: int = 0  # first-pass replies only
    fp_prompt_chars: int = 0
    fp_completion_tokens: int = 0
    examples: list[str] = field(default_factory=list)
    not_found_by: Counter = field(default_factory=Counter)  # NOT_FOUND_CATEGORIES
    other_examples: list[str] = field(default_factory=list)
    engine: GroundingStats = field(default_factory=GroundingStats)  # as evals.run reports it
    engine_profiles: list[str] = field(default_factory=list)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RESULTS / "fabrication_check.md")
    args = ap.parse_args(argv)

    base = ResponseStore()
    rerank_rows = {k: r for k, r in base.entries.items() if r["schema"] == "RerankBatch"}
    tags = sorted({r["tag"] for r in rerank_rows.values()})
    snapshot = load_snapshot()
    profiles = [p for p in load_profiles() if p.id in snapshot["profiles"]]

    # key -> (version, tag, profile id, first_pass)
    owner: dict[str, tuple[str, str, str, bool]] = {}
    key_chars: dict[str, int] = {}  # first-pass key -> prompt length
    uncached: dict[str, dict[str, int]] = defaultdict(dict)  # version -> profile -> uncached 1st-pass batches (rn 12)
    stats: dict[tuple[str, str], VersionStats] = defaultdict(VersionStats)
    prompt_chars: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))  # version -> profile -> chars per batch

    for version in PROMPT_SPECS:
        templates = load_prompt(version)
        for ep in profiles:
            cands = [candidate_from_json(c) for c in snapshot["profiles"][ep.id]["candidates"]]
            # first pass, by direct key reconstruction
            for rn in RERANK_NS:
                head = cands[:rn]
                for i in range(0, len(head), BATCH_SIZE):
                    prompt = build_prompt(ep.profile, head[i:i + BATCH_SIZE], templates, prompt_version=version)
                    hit = False
                    for tag in tags:
                        k = cache_key(tag, "RerankBatch", 0, prompt)
                        if k in rerank_rows:
                            hit = True
                            owner.setdefault(k, (version, tag, ep.id, True))
                            key_chars[k] = len(prompt)
                    if rn == 12:
                        prompt_chars[version][ep.id].append(len(prompt))
                        uncached[version][ep.id] = uncached[version].get(ep.id, 0) + (not hit)
            # re-asks (and the engine's own grounding numbers), by offline replay
            for tag in tags:
                model = tag.split(":", 1)[1].split("@", 1)[0]
                store = RecordingStore(base)
                llm = CachingLLM(tag, model, store, inner=None, offline=True)
                ms = MatchStats()
                try:
                    rank_pool(llm, ep.profile, cands, ms, use_cache=False, rerank_n=12,
                              batch_size=BATCH_SIZE, prompt_version=version)
                    completed = True
                except (LLMAbort, LLMError):
                    completed = False
                for k in store.read:
                    if k in rerank_rows:
                        owner.setdefault(k, (version, tag, ep.id, False))
                if completed:
                    vs = stats[(version, tag)]
                    vs.engine.add(ms.grounding)
                    vs.engine_profiles.append(ep.id)

    # per-quote measurement on every attributed reply
    by_profile = {ep.id: {c["hit"]["id"]: c["description"] for c in snapshot["profiles"][ep.id]["candidates"]}
                  for ep in profiles}
    hits = {ep.id: {c["hit"]["id"]: candidate_from_json(c).hit for c in snapshot["profiles"][ep.id]["candidates"]}
            for ep in profiles}
    for k, (version, tag, pid, first) in owner.items():
        row = rerank_rows[k]
        vs = stats[(version, tag)]
        vs.replies += 1
        vs.first_pass_replies += first
        vs.prompt_tokens += row.get("prompt_tokens") or 0
        vs.completion_tokens += row.get("completion_tokens") or 0
        if first:
            vs.fp_prompt_tokens += row.get("prompt_tokens") or 0
            vs.fp_completion_tokens += row.get("completion_tokens") or 0
            vs.fp_prompt_chars += key_chars.get(k, 0)
        vs.profiles.add(pid)
        if "output" not in row:
            continue
        batch = RerankBatch.model_validate_json(row["output"])
        spec = PROMPT_SPECS[version]
        for a in batch.results:
            desc = by_profile[pid].get(a.job_id)
            if desc is None:
                continue
            vs.jobs.add((pid, a.job_id))
            text = JobText(desc)
            for r in a.reasons:
                vs.proposed += 1
                check = text.check(r.quote)
                if check.method == "exact":
                    vs.exact += 1
                elif check.method == "fuzzy":
                    vs.fuzzy += 1
                elif check.method == "too_short":
                    vs.too_short += 1
                else:
                    vs.not_found += 1
                    if len(vs.examples) < 8:
                        vs.examples.append(f"{pid} job {a.job_id} (best {check.similarity:.2f}): {r.quote[:140]}")
                    cat = classify_not_found(r.quote, hits[pid][a.job_id])
                    vs.not_found_by[cat] += 1
                    if cat == "other":
                        vs.other_examples.append(f"{pid} job {a.job_id} (best {check.similarity:.2f}): "
                                                 f"{' / '.join(r.quote.split(chr(10)))[:160]}")
            ground_reasons(text, a.reasons, vs.grounding, require_profile_match=spec.require_profile_match)

    unattributed = [r for k, r in rerank_rows.items() if k not in owner]
    write_report(args.out, stats, rerank_rows, unattributed, tags, profiles, prompt_chars, uncached)
    print(f"wrote {args.out}")
    return 0


def pct(a: int, b: int) -> str:
    return f"{a / b:.1%}" if b else "-"


def not_found_breakdown(version: str, tag: str, vs: VersionStats) -> list[str]:
    """What the not-found quotes copy: prompt metadata (and which field) vs anything else."""
    n = vs.not_found
    meta = sum(vs.not_found_by[c] for c in METADATA_CATEGORIES)
    lines = [f"#### {version} @ {tag}: not-found breakdown", "",
             "| what the quote copies | not-found quotes | share of not-found | share of all quotes |",
             "|---|---|---|---|"]
    for cat in NOT_FOUND_CATEGORIES:
        if cat == "other":
            lines.append(f"| **prompt metadata, total** | **{meta}** | **{pct(meta, n)}** | **{pct(meta, vs.proposed)}** |")
        c = vs.not_found_by[cat]
        lines.append(f"| {cat} | {c} | {pct(c, n)} | {pct(c, vs.proposed)} |")
    lines.append(f"| all not found | {n} | {pct(n, n)} | {pct(n, vs.proposed)} |")
    if vs.other_examples:
        lines += ["", "\"other\" (not job metadata; read them, they include joined lines and profile text):", ""]
        lines += [f"- {e}" for e in vs.other_examples]
    return lines + [""]


def provenance(stats: dict[tuple[str, str], VersionStats], dev: list[str]) -> list[str]:
    """Where the "27% -> 3%" claim came from, and the measured numbers to use instead."""
    lines = ['## Where "27% -> 3%" came from', "",
             'Searched 2026-12-15, with no hits for "27%", "3%" (as a grounding figure) or "fabricat":',
             "the repo excluding .venv (README, CLAUDE.md, DEPLOY_AWS.md, docs/, evals/ including both",
             'results reports, scripts/, app/ comments, prompts/), `git log --all -S "27%" --oneline` (no commits) and',
             '`git log --all --grep "fabricat" -i --oneline` (no commits).', ""]
    measured = []
    for version in ESTIMATE_VERSIONS:
        for (v, tag), vs in sorted(stats.items()):
            if v != version or not vs.replies:
                continue
            n_dev = len(vs.profiles & set(dev))
            meta = sum(vs.not_found_by[c] for c in METADATA_CATEGORIES)
            measured.append(f"- {version} @ {tag}: fabricated {pct(vs.not_found, vs.proposed)} "
                            f"({vs.not_found}/{vs.proposed} quotes, {meta} of them prompt metadata), full pass "
                            f"{pct(vs.grounding.kept, vs.grounding.proposed)}, on {n_dev} dev profiles.")
    if measured:
        lines += ["Use the measured v1 vs v4 numbers in the table at the top of this report instead:", ""] + measured
    else:
        lines.append("No rerank_v1 / rerank_v4 replies are cached yet, so there is no measured comparison.")
    return lines + [""]


def write_report(out: Path, stats, rerank_rows, unattributed, tags, profiles, prompt_chars, uncached) -> None:
    lines = ["# Fabricated-quote check (offline cache only)", "",
             "Generated by `python -m evals.fabrication_check`. No API calls: every number comes from",
             "`evals/cache/llm.jsonl` replies attributed to a prompt version by rebuilding its prompts.", "",
             f"Cache: {len(rerank_rows)} re-rank replies, model tags: {', '.join(tags) or 'none'}. "
             f"Unattributed re-rank replies: {len(unattributed)}.", "",
             "**fabricated** = proposed quotes that fail both the exact and the fuzzy "
             f"(>= {FUZZY_MIN}) match against the full description, before any boilerplate/heading/duplicate/"
             "profile_match filter. **too short** = under 3 words, never searched. "
             "**full pass** = kept / proposed after every filter (evals.run's \"grounding (all)\").", "",
             "| Version @ model | profiles | jobs | replies (1st pass + re-ask) | quotes | exact | fuzzy | "
             "fabricated | too short | full pass (per reply) | full pass (engine, completed profiles) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (version, tag), vs in sorted(stats.items()):
        if not vs.replies:
            continue
        eng = vs.engine
        lines.append(
            f"| {version} @ {tag} | {len(vs.profiles)} | {len(vs.jobs)} | {vs.replies} "
            f"({vs.first_pass_replies} + {vs.replies - vs.first_pass_replies}) | {vs.proposed} | "
            f"{pct(vs.exact, vs.proposed)} | {pct(vs.fuzzy, vs.proposed)} | "
            f"**{pct(vs.not_found, vs.proposed)}** ({vs.not_found}) | {pct(vs.too_short, vs.proposed)} | "
            f"{pct(vs.grounding.kept, vs.grounding.proposed)} ({vs.grounding.kept}/{vs.grounding.proposed}) | "
            f"{pct(eng.kept, eng.proposed)} ({eng.kept}/{eng.proposed}, n={len(vs.engine_profiles)}) |")
    versions_seen = sorted({v for (v, _), vs in stats.items() if vs.replies})
    missing = [v for v in PROMPT_SPECS if v not in versions_seen]
    lines += ["", f"Versions with cached re-rank replies: {', '.join(versions_seen) or 'none'}. "
              f"No cached replies: {', '.join(missing) or 'none'}.", ""]

    for (version, tag), vs in sorted(stats.items()):
        if vs.replies:
            g = vs.grounding
            lines += [f"### {version} @ {tag}: drop reasons", "",
                      f"not found {g.dropped_not_found}, too short {g.dropped_too_short}, boilerplate "
                      f"{g.dropped_boilerplate}, heading {g.dropped_heading}, duplicate {g.dropped_duplicate}, "
                      f"no profile_match {g.dropped_no_profile_match}, over the 3-reason limit {g.dropped_over_limit}.", ""]
            if vs.examples:
                lines += ["Not-found examples:", ""] + [f"- {e}" for e in vs.examples] + [""]
            lines += not_found_breakdown(version, tag, vs)

    # token estimate, only for versions that still have uncached dev batches (calibrated on cached v4 replies)
    dev = [p.id for p in profiles if p.split == "dev"]
    v4 = [vs for (v, _), vs in stats.items() if v == "rerank_v4" and vs.first_pass_replies]
    pending = [v for v in ESTIMATE_VERSIONS if sum(uncached[v].get(p, 0) for p in dev)]
    if v4 and pending:
        vs = v4[0]
        fp = vs.first_pass_replies
        reasks = vs.replies - fp
        tpc = vs.fp_prompt_tokens / vs.fp_prompt_chars
        out_fp = vs.fp_completion_tokens / fp
        reask_rate = reasks / fp
        reask_tok = ((vs.prompt_tokens - vs.fp_prompt_tokens)
                     + (vs.completion_tokens - vs.fp_completion_tokens)) / max(1, reasks)
        lines += [f"## Estimate: re-running {' and '.join(pending)} on dev", "",
                  f"Calibrated on the {fp} cached rerank_v4 first-pass replies: {tpc:.3f} prompt tokens per prompt "
                  f"character, {out_fp:,.0f} completion tokens per batch; {reask_rate:.2f} re-asks per batch at "
                  f"{reask_tok:,.0f} tokens each (in + out). Other versions' re-ask rates may differ.", "",
                  "| version | dev profiles | 1st-pass batches | uncached batches | prompt chars | "
                  "est. tokens, all batches | est. tokens, uncached only |",
                  "|---|---|---|---|---|---|---|"]
        tot_all = tot_unc = 0.0
        for version in pending:
            batches = sum(len(prompt_chars[version][p]) for p in dev)
            chars = sum(sum(prompt_chars[version][p]) for p in dev)
            unc = sum(uncached[version].get(p, 0) for p in dev)
            per_batch = chars / batches * tpc + out_fp + reask_rate * reask_tok
            est_all = batches * per_batch
            est_unc = unc * per_batch
            tot_all += est_all
            tot_unc += est_unc
            lines.append(f"| {version} | {len(dev)} | {batches} | {unc} | {chars:,} | ~{est_all:,.0f} | **~{est_unc:,.0f}** |")
        days = "so expect it to span two days" if tot_unc > GROQ_DAILY_TOKENS else "so it fits in one day"
        variants = ",".join(f"{v}@groq:openai/gpt-oss-20b" for v in pending)
        lines += ["", f"Re-rank tokens on `openai/gpt-oss-20b`: **~{tot_unc:,.0f}** with the cache "
                  f"(~{tot_all:,.0f} from scratch). Groq free tier for that model: {GROQ_DAILY_TOKENS:,} tokens/day, "
                  f"1,000 requests/day (`app/llm/quotas.py`), 8,000 tokens/minute, {days}. "
                  "Judge calls go to Gemini and are extra unless `--no-judge`.",
                  "", "Command (not run), dev only, no judge:", "", "```bash",
                  f'python -m evals.run --split dev --variants "{variants}" --no-judge',
                  "python -m evals.fabrication_check   # then re-measure from the new cache rows", "```", "",
                  "A daily-quota stop is resumable: re-running the same command replays the cached replies "
                  "and asks only for the rest.", ""]

    lines += provenance(stats, dev)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    raise SystemExit(main())
