"""How many users fit in the free tiers with incremental nightly runs?

    python scripts/capacity_sim.py --night 1     # cold: first night for each demo profile
    python scripts/ingest.py                     # real ingest: the next day's jobs
    python scripts/capacity_sim.py --night 2     # incremental: only new/changed jobs re-ranked
    python scripts/capacity_sim.py --report      # estimate from the recorded nights

Each night runs the 3 demo profiles exactly as the worker runs a nightly request
(incremental, RERANK_N_NIGHTLY, the re-rank fallback chain, already-delivered jobs excluded)
and records tokens / calls in evals/capacity/state.json. The report turns that into
users per day per quota (app/llm/quotas.py) and writes evals/capacity/<date>.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.llm import FakeLLM, get_llm, rerank_chain  # noqa: E402
from app.llm.quotas import daily_limit  # noqa: E402
from app.llm.usage import DbUsageRecorder  # noqa: E402
from app.matching.engine import PROMPT_VERSION, match_profile  # noqa: E402
from match_demo import PROFILES  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "evals" / "capacity"
STATE = OUT / "state.json"
GROQ_TPM = 8_000


def run_night(night: int) -> None:
    settings = get_settings()
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"nights": {}, "delivered": {}}
    llm = get_llm(settings, "rerank", recorder=DbUsageRecorder(settings.database_url))
    embedder = get_embedder(settings)
    embedder.embed_query("warm up")
    rows = []
    with get_connection(settings.database_url, autocommit=True) as conn:
        jobs = conn.execute("SELECT count(*) FROM jobs WHERE is_active").fetchone()[0]
        for p in PROFILES:
            delivered = state["delivered"].get(p.name, [])
            calls_before = len(getattr(llm, "calls", []))
            start = time.perf_counter()
            result = match_profile(conn, embedder, llm, p, rerank_n=settings.rerank_n_nightly, incremental=True,
                                   exclude_job_ids=delivered, batch_size=settings.rerank_batch_size)
            wall = time.perf_counter() - start
            s = result.stats
            calls = getattr(llm, "calls", [])[calls_before:]
            row = {
                "profile": p.name, "run_id": result.run_id, "pool": len(s.pool_ids),
                "considered": s.reranked, "cache_hits": s.cache_hits, "new_candidates": s.new_candidates,
                "llm_skipped": s.llm_skipped, "llm_calls": len(calls), "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens, "models_used": s.models_used,
                "jobs_lost": s.jobs_lost, "top3": [m.hit.id for m in result.matches], "wall_s": round(wall, 1),
            }
            rows.append(row)
            state["delivered"][p.name] = delivered + row["top3"]
            print(f"night {night} | {p.name:38} new {s.new_candidates:2} cached {s.cache_hits:2} "
                  f"calls {len(calls)} tokens {s.prompt_tokens}+{s.completion_tokens} "
                  f"lost {s.jobs_lost} wall {wall:.0f}s top3 {row['top3']}")
    state["nights"][str(night)] = {"date": date.today().isoformat(), "active_jobs": jobs,
                                   "prompt_version": PROMPT_VERSION, "chain": rerank_chain(settings), "runs": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _agent_and_resume_tokens() -> tuple[int, int]:
    """Prompt tokens of one agent turn and one resume extraction (built offline, no LLM)."""
    from app.bot.agent import AgentContext, decide
    from app.bot.resume import extract_profile
    fake = FakeLLM(responder=lambda p: "{}")
    details = {"title": "Associate Software Development Engineer", "company": "Hevo Data", "location": "Bengaluru",
               "url": "https://example.com/job", "seniority": "entry", "fit_score": 8, "low_confidence": False,
               "reasons": [{"claim": "You build Python APIs, the core of this role.",
                            "quote": "Build and maintain backend services in Python", "profile_match": "Python"}] * 2,
               "concerns": ["Onsite in Bengaluru"]}
    matches = [{"job_id": i, "details": details, "feedback": None} for i in range(3)]
    turns = [{"role": r, "text": "Can you find me more remote backend roles that use FastAPI and Postgres?"}
             for r in ("user", "assistant") * 3]
    try:
        decide(fake, AgentContext(PROFILES[0], matches, turns, "Wants backend roles, prefers remote."),
               "show me remote backend jobs please")
    except Exception:  # noqa: BLE001 - only the prompt size matters
        pass
    agent = len(fake.prompts[0]) // 4 if fake.prompts else 0
    fake = FakeLLM(responder=lambda p: "{}")
    try:
        extract_profile(fake, "Final-year CS student. Python, FastAPI, React, SQL. " * 40)
    except Exception:  # noqa: BLE001
        pass
    resume = len(fake.prompts[0]) // 4 if fake.prompts else 0
    return agent, resume


def report() -> str:
    settings = get_settings()
    state = json.loads(STATE.read_text(encoding="utf-8"))
    n1, n2 = state["nights"].get("1"), state["nights"].get("2")
    if not (n1 and n2):
        raise SystemExit("run --night 1, a real ingest, then --night 2 first")

    def per_user(night):
        runs = night["runs"]
        tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in runs) / len(runs)
        calls = sum(r["llm_calls"] for r in runs) / len(runs)
        return tok, calls

    cold_tok, cold_calls = per_user(n1)
    warm_tok, warm_calls = per_user(n2)
    chain = [m for _, m in rerank_chain(settings)]
    primary = chain[0]
    lim = daily_limit(primary)
    agent_prompt, resume_prompt = _agent_and_resume_tokens()
    agent_call = agent_prompt + 300  # + a short JSON reply
    resume_call = resume_prompt + 300

    lines = [f"# Capacity estimate ({date.today().isoformat()})", ""]
    lines += ["Demo profiles run as nightly requests (incremental, "
              f"RERANK_N_NIGHTLY={settings.rerank_n_nightly}, prompt {n2['prompt_version']}).",
              f"Night 1: {n1['date']}, {n1['active_jobs']:,} active jobs. "
              f"Night 2: {n2['date']}, {n2['active_jobs']:,} active jobs after a real ingest.", "",
              "| Profile | Night | New jobs to LLM | Cached | LLM calls | Tokens (in+out) | Lost | Wall |",
              "|---|---|---|---|---|---|---|---|"]
    for night, data in (("1 (cold)", n1), ("2 (incremental)", n2)):
        for r in data["runs"]:
            lines.append(f"| {r['profile']} | {night} | {r['new_candidates']} | {r['cache_hits']} | {r['llm_calls']} "
                         f"| {r['prompt_tokens'] + r['completion_tokens']:,} | {r['jobs_lost']} | {r['wall_s']}s |")
    lines += ["", f"Per user: first night {cold_tok:,.0f} tokens / {cold_calls:.1f} calls; "
              f"a following night {warm_tok:,.0f} tokens / {warm_calls:.1f} calls.", ""]

    tpd, rpd = lim.tokens or 0, lim.requests or 0

    def users(tokens_per_user, calls_per_user):
        by_tokens = tpd / tokens_per_user if tokens_per_user else float("inf")
        by_requests = rpd / calls_per_user if calls_per_user else float("inf")
        return min(by_tokens, by_requests), ("tokens" if by_tokens <= by_requests else "requests")

    steady, steady_bound = users(warm_tok, warm_calls)
    cold, _ = users(cold_tok, cold_calls)
    nightly_minutes = warm_tok * steady / GROQ_TPM if steady != float("inf") else 0
    lines += [f"## Re-rank model {primary} ({tpd:,} tokens/day, {rpd:,} requests/day, {GROQ_TPM:,} tokens/min)", "",
              f"- Steady state (every user already had a first night): **{steady:,.0f} users/night**, "
              f"bound by {steady_bound}; the nightly batch then needs ~{nightly_minutes:,.0f} min at "
              f"{GROQ_TPM:,} TPM.",
              f"- New users cost a full first night: {cold:,.0f} brand-new users/day if that's all the model does.",
              f"- Mixed: with N new users per day, steady users = ({tpd:,} - N x {cold_tok:,.0f}) / {warm_tok:,.0f}.",
              "- On-demand /matches (12 jobs, cached jobs reused) costs up to about a first night each.", "",
              f"Fallbacks ({', '.join(chain[1:]) or 'none'}) each add their own daily quota, but "
              "gpt-oss-120b is also the agent / resume model, so re-rank spill-over there reduces chat capacity.", "",
              "## Agent and resume extraction (gpt-oss-120b)", "",
              f"- One agent turn ~{agent_call:,} tokens (prompt {agent_prompt:,} measured, reply ~300 assumed); "
              f"one resume extraction ~{resume_call:,}.",
              f"- 200,000 tokens/day = ~{200_000 // agent_call:,} agent messages/day in total, "
              f"or e.g. {200_000 // (agent_call * 3 + resume_call // 10):,} users sending 3 messages/day.", ""]
    text = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{date.today().isoformat()}.md"
    path.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nwritten to {path}")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--night", type=int, choices=(1, 2))
    group.add_argument("--report", action="store_true")
    parser.add_argument("--reset", action="store_true", help="with --night 1: forget earlier nights")
    args = parser.parse_args(argv)
    if args.reset and STATE.exists():
        STATE.unlink()
    if args.night:
        run_night(args.night)
    else:
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
