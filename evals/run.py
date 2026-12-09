"""Measure retrieval, ranking and reasons: python -m evals.run [--split dev|test|all] [--offline]

  retrieval   recall@12 / recall@20 of label-2 jobs for vector / text / hybrid search
  ranking     NDCG@3, NDCG@10, precision@3 for hybrid alone vs hybrid + LLM re-rank
              (each VARIANT = prompt version @ provider:model)
  reasons     an LLM judge (a different model from the re-ranker) rates every shown reason:
              does the quote support the claim (yes/partial/no), is it relevant to the profile;
              agreement with your own reason labels (evals/reason_labels.jsonl)
  also        grounding pass rate, stability (top-3 overlap over --stability runs), tokens, latency

Writes evals/results/<date>_<git sha>.json and .md, with dev and test reported separately.
Default split is dev: tune on dev, run --split test only for final numbers.

Every LLM call goes through evals/llm_cache.py (cached by prompt; --offline replays only and
never calls a provider). The first online run freezes retrieval results and candidate job
texts in evals/cache/snapshot.json.gz, so later runs (and --offline) don't depend on the
jobs table; --refresh-snapshot rebuilds it (cached LLM replies then no longer match).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.llm.base import LLMError, LLMQuotaExhausted  # noqa: E402
from app.matching.engine import Candidate, MatchStats, rank_pool  # noqa: E402
from app.matching.grounding import GroundingStats  # noqa: E402
from evals import metrics as M  # noqa: E402
from evals.common import (  # noqa: E402
    EVALS, REASON_LABELS, REASONS_TO_LABEL, RESULTS, EvalProfile, current_labels, current_reason_labels,
    graded, load_profiles, read_jsonl, write_jsonl,
)
from evals.judge import judge_reasons, reason_id  # noqa: E402
from evals.llm_cache import (  # noqa: E402
    CachingLLM, OfflineCacheMiss, ResponseStore, candidate_from_json, candidate_to_json, load_snapshot, save_snapshot,
)

VARIANTS = ["rerank_v4@groq:openai/gpt-oss-20b", "rerank_v3@groq:openai/gpt-oss-20b",
            "rerank_v4@groq:openai/gpt-oss-120b", "rerank_v3@groq:openai/gpt-oss-120b"]
JUDGE = "gemini:gemini-3.5-flash"
JUDGE_FALLBACK = "groq:openai/gpt-oss-120b"
RETRIEVAL_KS = (12, 20)
METHODS = ("vector", "text", "hybrid")
REASON_SAMPLE = 50


@dataclass(frozen=True)
class Variant:
    prompt_version: str
    provider: str
    model: str

    @classmethod
    def parse(cls, spec: str) -> Variant:
        prompt, _, target = spec.partition("@")
        provider, _, model = target.partition(":")
        if not (prompt and provider and model):
            raise ValueError(f"variant must look like rerank_v4@groq:openai/gpt-oss-20b, got {spec!r}")
        return cls(prompt, provider, model)

    @property
    def name(self) -> str:
        return f"{self.prompt_version}@{self.provider}:{self.model}"


# LLM factory: (provider, model, sample) -> client with generate_json / calls (a CachingLLM in practice)
LLMFactory = Callable[[str, str, int], Any]


@dataclass
class VariantRun:
    variant: Variant
    per_profile: dict[str, dict[str, Any]] = field(default_factory=dict)
    status: str = "ok"
    missing: list[str] = field(default_factory=list)  # profiles without results (offline miss, LLM error)


def _ranking(candidates: list[Candidate], matches, scored) -> list[int]:
    """Shown matches, then the other eligible jobs by fit, then the rest in retrieval order."""
    order: list[int] = []
    for jid in [m.hit.id for m in matches] + [m.hit.id for m in scored] + [c.id for c in candidates]:
        if jid not in order:
            order.append(jid)
    return order


def ranking_metrics(ranked: list[int], grades: dict[int, int]) -> dict[str, float | None]:
    return {
        "ndcg@3": M.ndcg_at_k(ranked, grades, 3), "ndcg@10": M.ndcg_at_k(ranked, grades, 10),
        "p@3": M.precision_at_k(ranked, grades, 3, min_grade=1),
        "p@3_great": M.precision_at_k(ranked, grades, 3, min_grade=2),
        "judged@3": M.judged_at_k(ranked, grades, 3), "judged@10": M.judged_at_k(ranked, grades, 10),
    }


def retrieval_metrics(retrieval: dict[str, list[int]], grades: dict[int, int]) -> dict[str, dict[str, Any]]:
    great = {j for j, g in grades.items() if g == 2}
    out = {}
    for method in METHODS:
        ranked = retrieval.get(method, [])
        out[method] = {f"recall@{k}": M.recall_at_k(ranked, great, k) for k in RETRIEVAL_KS}
        out[method]["judged@20"] = M.judged_at_k(ranked, grades, 20)
    return out


def run_variant(variant: Variant, profiles: list[EvalProfile], snapshot: dict, labels, llm_for: LLMFactory, *,
                rerank_n: int, judge_for: Callable[[], Any] | None = None, sample: int = 0) -> VariantRun:
    run = VariantRun(variant)
    for ep in profiles:
        cands = [candidate_from_json(c) for c in snapshot["profiles"][ep.id]["candidates"]]
        llm = llm_for(variant.provider, variant.model, sample)
        stats = MatchStats()
        try:
            matches, scored = rank_pool(llm, ep.profile, cands, stats, use_cache=False, rerank_n=rerank_n,
                                        prompt_version=variant.prompt_version)
        except LLMQuotaExhausted as exc:
            run.status = f"stopped: daily quota ({exc})"
            run.missing += [p.id for p in profiles if p.id not in run.per_profile]
            break
        except OfflineCacheMiss:
            run.missing.append(ep.id)
            continue
        if getattr(llm, "offline_misses", 0):  # incomplete replay: don't report numbers from a partial run
            run.missing.append(ep.id)
            continue
        ranked = _ranking(cands, matches, scored)  # rank_pool already summed tokens/latency into stats
        shown = [{"reason_id": reason_id(ep.id, m.hit.id, r.claim, r.quote), "profile_id": ep.id,
                  "job_id": m.hit.id, "title": m.hit.title, "company": m.hit.company, "claim": r.claim,
                  "quote": r.quote, "profile_match": r.profile_match} for m in matches for r in m.reasons]
        row: dict[str, Any] = {
            "split": ep.split, "top3": [m.hit.id for m in matches], "ranked": ranked[:20],
            "metrics": ranking_metrics(ranked, graded(labels, ep.id)),
            "grounding": stats.grounding.as_dict(), "grounding_shown": stats.grounding_shown.as_dict(),
            "jobs_lost": stats.jobs_lost, "llm_calls": stats.llm_calls,
            "prompt_tokens": stats.prompt_tokens, "completion_tokens": stats.completion_tokens,
            "llm_latency_ms": stats.llm_latency_ms, "reasons": shown,
            "cache": {"hits": getattr(llm, "hits", 0), "misses": getattr(llm, "misses", 0)},
        }
        if judge_for is not None and shown:
            try:
                verdicts = judge_reasons(judge_for(), ep.profile, shown)
                for r, v in zip(shown, verdicts):
                    r["judge"] = v.model_dump(exclude={"id"}) if v else None
            except (LLMQuotaExhausted, OfflineCacheMiss, LLMError) as exc:
                row["judge_error"] = f"{type(exc).__name__}: {exc}"[:200]
        run.per_profile[ep.id] = row
    return run


def baseline_rows(profiles: list[EvalProfile], snapshot: dict, labels) -> dict[str, dict[str, Any]]:
    out = {}
    for ep in profiles:
        snap = snapshot["profiles"][ep.id]
        grades = graded(labels, ep.id)
        ranked = [c["hit"]["id"] for c in snap["candidates"]]
        out[ep.id] = {"split": ep.split, "ranking": ranking_metrics(ranked, grades),
                      "retrieval": retrieval_metrics(snap["retrieval"], grades), "labelled": len(grades),
                      "great": sum(g == 2 for g in grades.values())}
    return out


# --- aggregation -----------------------------------------------------------------------------------

def _sum_grounding(rows, key: str) -> dict[str, Any]:
    proposed = sum(r[key].get("proposed", 0) for r in rows)
    kept = sum(r[key].get("kept", 0) for r in rows)
    return {"kept": kept, "proposed": proposed, "pass_rate": kept / proposed if proposed else None}


def judge_rates(reasons: list[dict]) -> dict[str, Any]:
    judged = [r["judge"] for r in reasons if r.get("judge")]
    n = len(judged)
    if not n:
        return {"judged": 0}
    return {"judged": n, "of": len(reasons),
            "supports_yes": sum(j["supports"] == "yes" for j in judged) / n,
            "supports_partial": sum(j["supports"] == "partial" for j in judged) / n,
            "supports_no": sum(j["supports"] == "no" for j in judged) / n,
            "relevant": sum(j["relevant"] == "yes" for j in judged) / n}


def summarize_variant(run: VariantRun, split: str) -> dict[str, Any]:
    rows = [r for r in run.per_profile.values() if r["split"] == split]
    keys = ("ndcg@3", "ndcg@10", "p@3", "p@3_great", "judged@3", "judged@10")
    reasons = [x for r in rows for x in r["reasons"]]
    return {
        "variant": run.variant.name, "status": run.status, "profiles": len(rows),
        "missing": [p for p in run.missing],
        **{k: M.mean([r["metrics"][k] for r in rows]) for k in keys},
        "grounding_all": _sum_grounding(rows, "grounding"), "grounding_shown": _sum_grounding(rows, "grounding_shown"),
        "jobs_lost": sum(r["jobs_lost"] for r in rows),
        "prompt_tokens_per_profile": M.mean([r["prompt_tokens"] for r in rows]),
        "completion_tokens_per_profile": M.mean([r["completion_tokens"] for r in rows]),
        "llm_latency_s_per_profile": M.mean([r["llm_latency_ms"] / 1000 for r in rows]),
        "judge": judge_rates(reasons),
    }


def summarize_baseline(base: dict[str, dict[str, Any]], split: str) -> dict[str, Any]:
    rows = [r for r in base.values() if r["split"] == split]
    out = {"profiles": len(rows), "labelled_jobs": sum(r["labelled"] for r in rows),
           "great_jobs": sum(r["great"] for r in rows),
           "ranking": {k: M.mean([r["ranking"][k] for r in rows]) for k in
                       ("ndcg@3", "ndcg@10", "p@3", "p@3_great", "judged@3", "judged@10")},
           "retrieval": {}}
    for method in METHODS:
        out["retrieval"][method] = {k: M.mean([r["retrieval"][method][k] for r in rows])
                                    for k in (*[f"recall@{k}" for k in RETRIEVAL_KS], "judged@20")}
        out["retrieval"][method]["profiles_with_great"] = sum(
            r["retrieval"][method]["recall@12"] is not None for r in rows)
    return out


def stability(runs: list[VariantRun], split: str) -> dict[str, Any]:
    per = []
    for pid, row in runs[0].per_profile.items():
        if row["split"] != split:
            continue
        tops = [r.per_profile[pid]["top3"] for r in runs if pid in r.per_profile]
        if len(tops) == len(runs):
            per.append(M.mean_pairwise_overlap(tops, 3))
    return {"runs": len(runs), "profiles": len(per), "mean_top3_overlap": M.mean(per)}


def agreement(reasons: list[dict], mine: dict[str, dict[str, str]]) -> dict[str, Any]:
    pairs = [(r["judge"], mine[r["reason_id"]]) for r in reasons if r.get("judge") and r["reason_id"] in mine]
    if not pairs:
        return {"n": 0}
    out: dict[str, Any] = {"n": len(pairs)}
    for k in ("supports", "relevant"):
        a, b = [j[k] for j, _ in pairs], [m[k] for _, m in pairs]
        out[k] = {"agreement": M.percent_agreement(a, b), "kappa": M.cohen_kappa(a, b)}
    return out


def sample_reasons(reasons: list[dict], snapshot: dict, n: int = REASON_SAMPLE, seed: int = 7) -> list[dict]:
    """A fixed sample for you to label, spread over profiles, with the job text around the quote."""
    rng = random.Random(seed)
    pool = sorted(reasons, key=lambda r: r["reason_id"])
    rng.shuffle(pool)
    by_profile: dict[str, list[dict]] = {}
    for r in pool:
        by_profile.setdefault(r["profile_id"], []).append(r)
    picked: list[dict] = []
    while len(picked) < n and any(by_profile.values()):
        for pid in sorted(by_profile):
            if by_profile[pid] and len(picked) < n:
                picked.append(by_profile[pid].pop())
    out = []
    for r in picked:
        desc = next((c["description"] for c in snapshot["profiles"][r["profile_id"]]["candidates"]
                     if c["hit"]["id"] == r["job_id"]), "")
        i = desc.lower().find(r["quote"][:40].lower())
        context = desc[max(0, i - 400): i + len(r["quote"]) + 400] if i >= 0 else desc[:900]
        out.append({k: r[k] for k in ("reason_id", "profile_id", "job_id", "title", "company", "claim", "quote",
                                      "profile_match")} | {"context": context})
    return out


# --- report ---------------------------------------------------------------------------------------------

def _f(x, pct: bool = False) -> str:
    if x is None:
        return "-"
    return f"{x:.0%}" if pct else f"{x:.3f}"


def _n(x) -> str:
    return "-" if x is None else f"{x:,.0f}"


def markdown(result: dict[str, Any]) -> str:
    meta = result["meta"]
    lines = [f"# Eval {meta['date']} ({meta['git']})", "",
             f"Split(s): {', '.join(result['splits'])}. Re-rank depth {meta['rerank_n']}. Judge: {meta['judge']}. "
             f"Snapshot: {meta['snapshot']}. Offline: {meta['offline']}.", ""]
    for split, s in result["splits"].items():
        b = s["baseline"]
        lines += [f"## {split}", "",
                  f"{b['profiles']} profiles, {b['labelled_jobs']} labelled jobs ({b['great_jobs']} rated 2). "
                  "Unlabelled jobs count as 0; judged@k = share of the top k that have a label.", "",
                  "### Retrieval (recall of label-2 jobs)", "",
                  "| Method | recall@12 | recall@20 | judged@20 | profiles with a 2 |", "|---|---|---|---|---|"]
        for m, r in b["retrieval"].items():
            lines.append(f"| {m} | {_f(r['recall@12'])} | {_f(r['recall@20'])} | {_f(r['judged@20'], True)} "
                         f"| {r['profiles_with_great']} |")
        lines += ["", "### Ranking", "",
                  "| Ranking | NDCG@3 | NDCG@10 | P@3 (>=1) | P@3 (=2) | judged@10 | profiles |",
                  "|---|---|---|---|---|---|---|"]
        r = b["ranking"]
        lines.append(f"| hybrid alone | {_f(r['ndcg@3'])} | {_f(r['ndcg@10'])} | {_f(r['p@3'])} | "
                     f"{_f(r['p@3_great'])} | {_f(r['judged@10'], True)} | {b['profiles']} |")
        for v in s["variants"]:
            lines.append(f"| + {v['variant']} | {_f(v['ndcg@3'])} | {_f(v['ndcg@10'])} | {_f(v['p@3'])} | "
                         f"{_f(v['p@3_great'])} | {_f(v['judged@10'], True)} | {v['profiles']}"
                         + (f" ({v['status']})" if v["status"] != "ok" else "") + " |")
        lines += ["", "### Reasons, grounding, cost", "",
                  "| Variant | grounding (all) | grounding (shown) | judge: supports yes / partial / no | "
                  "relevant | jobs lost | tokens in/out per profile | LLM s per profile |",
                  "|---|---|---|---|---|---|---|---|"]
        for v in s["variants"]:
            j = v["judge"]
            sup = (f"{_f(j.get('supports_yes'), True)} / {_f(j.get('supports_partial'), True)} / "
                   f"{_f(j.get('supports_no'), True)} (n={j.get('judged', 0)})")
            lines.append(f"| {v['variant']} | {_f(v['grounding_all']['pass_rate'], True)} | "
                         f"{_f(v['grounding_shown']['pass_rate'], True)} | {sup} | {_f(j.get('relevant'), True)} | "
                         f"{v['jobs_lost']} | {_n(v['prompt_tokens_per_profile'])} / "
                         f"{_n(v['completion_tokens_per_profile'])} | "
                         f"{_f(v['llm_latency_s_per_profile'])} |")
        st = s.get("stability")
        if st:
            lines += ["", f"Stability ({st['runs']} runs of {s['variants'][0]['variant']}, {st['profiles']} profiles): "
                      f"mean top-3 overlap {_f(st['mean_top3_overlap'])}."]
        ag = s.get("agreement")
        if ag and ag.get("n"):
            lines += ["", f"Judge vs your labels ({ag['n']} reasons): supports agreement "
                      f"{_f(ag['supports']['agreement'], True)} (kappa {_f(ag['supports']['kappa'])}), "
                      f"relevant agreement {_f(ag['relevant']['agreement'], True)} "
                      f"(kappa {_f(ag['relevant']['kappa'])})."]
        lines.append("")
    return "\n".join(lines)


def git_version() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=EVALS.parent, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "app", "prompts", "evals/run.py"],
                               capture_output=True, text=True, cwd=EVALS.parent).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


# --- wiring ---------------------------------------------------------------------------------------------

def ensure_snapshot(profiles: list[EvalProfile], snapshot: dict, *, offline: bool) -> dict:
    missing = [p for p in profiles if p.id not in snapshot["profiles"]]
    if not missing:
        return snapshot
    if offline:
        raise SystemExit(f"offline: no snapshot for {', '.join(p.id for p in missing)}; run once online first")
    from app.config import get_settings
    from app.db import get_connection
    from app.embeddings import get_embedder
    from app.matching.engine import build_pool
    from app.retrieval.hybrid import hybrid_search
    settings = get_settings()
    embedder = get_embedder(settings)
    with get_connection(settings.database_url) as conn:
        active = conn.execute("SELECT count(*) FROM jobs WHERE is_active").fetchone()[0]
        for ep in missing:
            p = ep.profile
            retrieval = {m: [h.id for h in hybrid_search(conn, embedder, p.query_text(), p.search_filters(),
                                                         limit=max(RETRIEVAL_KS), mode=m)] for m in METHODS}
            cands = build_pool(conn, embedder, p, MatchStats())
            snapshot["profiles"][ep.id] = {"retrieval": retrieval,
                                           "candidates": [candidate_to_json(c) for c in cands]}
            print(f"snapshot {ep.id}: {len(cands)} candidates")
    snapshot["created"] = snapshot.get("created") or date.today().isoformat()
    snapshot["active_jobs"] = snapshot.get("active_jobs") or active
    save_snapshot(snapshot)
    return snapshot


def make_factories(offline: bool, store: ResponseStore):
    from app.config import get_settings
    settings = get_settings()
    clients: dict[tuple[str, str], Any] = {}

    def real(provider: str, model: str):
        if offline:
            return None
        if (provider, model) not in clients:
            from app.llm import get_llm
            from app.llm.usage import DbUsageRecorder
            s = settings.model_copy(update={"llm_provider": provider, "llm_model_rerank": model,
                                            "llm_rerank_fallback_models": ""})
            client = get_llm(s, "rerank", recorder=DbUsageRecorder(settings.database_url))
            client.step = "eval"
            clients[(provider, model)] = client
        return clients[(provider, model)]

    def llm_for(provider: str, model: str, sample: int) -> CachingLLM:
        tag = f"{provider}:{model}@t{settings.llm_rerank_temperature}/s{settings.llm_seed}"
        return CachingLLM(tag, model, store, inner=real(provider, model), offline=offline, sample=sample)

    def has_key(provider: str) -> bool:
        key = getattr(settings, f"{provider}_api_key", None)
        return bool(key and key.get_secret_value())

    return llm_for, has_key


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--variants", default=",".join(VARIANTS),
                        help="comma list of prompt@provider:model; the first is the main variant")
    parser.add_argument("--judge", default=JUDGE, help="provider:model (must differ from every re-ranker)")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--stability", type=int, default=3, help="runs of the main variant (1 = off)")
    parser.add_argument("--rerank-n", type=int, default=12)
    parser.add_argument("--offline", action="store_true", help="replay cached LLM replies only (CI)")
    parser.add_argument("--refresh-snapshot", action="store_true")
    parser.add_argument("--resample-reasons", action="store_true")
    args = parser.parse_args(argv)

    profiles = load_profiles(split=args.split)
    labels = current_labels()
    snapshot = {"profiles": {}} if args.refresh_snapshot else load_snapshot()
    snapshot = ensure_snapshot(profiles, snapshot, offline=args.offline)
    store = ResponseStore()
    llm_for, has_key = make_factories(args.offline, store)
    variants = [Variant.parse(v.strip()) for v in args.variants.split(",") if v.strip()]

    judge_spec = args.judge
    if not args.offline and not has_key(judge_spec.split(":", 1)[0]):
        judge_spec = JUDGE_FALLBACK
    j_provider, _, j_model = judge_spec.partition(":")
    if any(v.model == j_model for v in variants):
        print(f"warning: judge {judge_spec} is also a re-ranker here; its verdicts on its own reasons are biased")
    judge_for = None if args.no_judge else (lambda: llm_for(j_provider, j_model, 0))

    runs = []
    for v in variants:
        run = run_variant(v, profiles, snapshot, labels, llm_for, rerank_n=args.rerank_n, judge_for=judge_for)
        print(f"{v.name}: {len(run.per_profile)} profiles, status {run.status}"
              + (f", missing {', '.join(run.missing)}" if run.missing else ""))
        runs.append(run)
    stab_runs = [runs[0]] + [run_variant(variants[0], profiles, snapshot, labels, llm_for, rerank_n=args.rerank_n,
                                         sample=i) for i in range(1, max(args.stability, 1))]

    base = baseline_rows(profiles, snapshot, labels)
    main_reasons = [r for row in runs[0].per_profile.values() for r in row["reasons"]]
    if args.resample_reasons or not REASONS_TO_LABEL.exists():
        dev_reasons = [r for r in main_reasons if runs[0].per_profile[r["profile_id"]]["split"] == "dev"]
        if dev_reasons:
            write_jsonl(REASONS_TO_LABEL, sample_reasons(dev_reasons, snapshot))
            print(f"wrote {min(REASON_SAMPLE, len(dev_reasons))} reasons to label -> {REASONS_TO_LABEL}")
    mine = current_reason_labels(REASON_LABELS)

    splits = ("dev", "test") if args.split == "all" else (args.split,)
    result: dict[str, Any] = {
        "meta": {"date": date.today().isoformat(), "git": git_version(), "rerank_n": args.rerank_n,
                 "judge": None if args.no_judge else judge_spec, "offline": args.offline,
                 "snapshot": f"{snapshot.get('created')} ({snapshot.get('active_jobs')} active jobs)",
                 "variants": [v.name for v in variants],
                 "cache": {"entries": len(store.entries)}},
        "splits": {},
    }
    for split in splits:
        result["splits"][split] = {
            "baseline": summarize_baseline(base, split),
            "variants": [summarize_variant(r, split) for r in runs],
            "stability": stability(stab_runs, split) if len(stab_runs) > 1 else None,
            "agreement": agreement([r for r in main_reasons
                                    if runs[0].per_profile[r["profile_id"]]["split"] == split], mine),
        }
    result["per_profile"] = {"baseline": base, **{r.variant.name: r.per_profile for r in runs}}

    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = RESULTS / f"{result['meta']['date']}_{result['meta']['git']}"
    stem.with_suffix(".json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    report = markdown(result)
    stem.with_suffix(".md").write_text(report, encoding="utf-8")
    print(report)
    print(f"written {stem}.json and .md")
    if not any(labels.values()):
        print("note: no labels yet: ranking/retrieval metrics are empty until you label (streamlit run evals/label_app.py)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
