"""Run the matcher for three sample profiles and print the top 3 with grounded reasons.

python scripts/match_demo.py [--only N] [--no-cache]

Uses LLM_PROVIDER / *_API_KEY from .env (gemini or groq), the real embedder and DATABASE_URL.
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.display import display_title  # noqa: E402
from app.llm import get_llm  # noqa: E402
from app.llm.usage import DbUsageRecorder  # noqa: E402
from app.matching.engine import PROMPT_SPECS, PROMPT_VERSION, MatchResult, match_profile  # noqa: E402
from app.matching.grounding import GroundingStats  # noqa: E402
from app.migrate import migrate  # noqa: E402
from app.profile import MinPay, Profile  # noqa: E402

PROFILES: list[Profile] = [
    Profile(
        name="Final-year CS student, Kolkata",
        target_roles=["software engineer", "backend developer", "full stack developer"],
        skills=["Python", "FastAPI", "Spring Boot", "React", "SQL", "Git"],
        years_exp=0,
        countries=["IN"],
        remote_ok=True,
        seniority=["intern", "entry"],
        dealbreakers=["unpaid", "service agreement"],
        notes="Final-year B.Tech CS student in Kolkata, graduating 2027. Open to relocating "
              "anywhere in India, and to remote roles. Looking for an internship or a first job.",
    ),
    Profile(
        name="Backend engineer, 3 years, Bengaluru",
        target_roles=["backend engineer", "software engineer"],
        skills=["Go", "Java", "Kafka", "PostgreSQL", "Kubernetes", "AWS", "microservices"],
        years_exp=3,
        countries=["IN"],
        remote_ok=False,
        seniority=["mid", "senior"],
        min_pay=MinPay(amount=2_500_000, currency="INR", period="year"),
        dealbreakers=["night shift"],
        notes="Based in Bengaluru, prefers to stay there. Has built payment and order services.",
    ),
    Profile(
        name="ML fresher",
        target_roles=["machine learning engineer", "data scientist"],
        skills=["Python", "PyTorch", "scikit-learn", "NLP", "SQL", "pandas"],
        years_exp=0,
        countries=["IN"],
        remote_ok=True,
        seniority=["intern", "entry"],
        functions=["data_ml"],
        notes="Recent graduate with ML projects (text classification, recommendation). "
              "Open to internships and entry-level roles anywhere in India or remote.",
    ),
]


def _wrap(text: str, indent: str) -> str:
    return textwrap.fill(text, width=100, initial_indent=indent, subsequent_indent=indent)


def grounding_line(label: str, g: GroundingStats) -> str:
    rate = f" ({g.kept / g.proposed:.0%})" if g.proposed else ""
    return (f"  {label}: {g.proposed} proposed, {g.kept} kept{rate} ({g.kept_exact} exact, {g.kept_fuzzy} fuzzy); "
            f"dropped {g.dropped_not_found} not found / {g.dropped_too_short} too short / "
            f"{g.dropped_duplicate} duplicate / {g.dropped_over_limit} over 3 / {g.dropped_boilerplate} boilerplate"
            f" / {g.dropped_heading} heading / {g.dropped_no_profile_match} no profile item; "
            f"re-asked {g.jobs_reasked}, recovered {g.jobs_recovered}")


def print_result(profile: Profile, result: MatchResult, seconds: float) -> None:
    s, g = result.stats, result.stats.grounding
    print("=" * 100)
    print(f"{profile.name}   [{result.prompt_version}]")
    print(f"  query: {result.query_text!r}  ->  searched as {result.searched_as!r}")
    print(f"  retrieved {s.retrieved}, dealbreakers dropped {len(s.dealbreaker_dropped)}, "
          f"near-duplicates collapsed {len(s.near_duplicates_collapsed)}, "
          f"re-ranked {s.reranked} (cache hits {s.cache_hits}), LLM calls {s.llm_calls} "
          f"({s.llm_failed_batches} failed, {s.llm_missing_jobs} jobs missing from replies), "
          f"eligible {s.eligible} ({s.eligible_confident} confident)")
    print(grounding_line("grounding, all jobs", g) + f"; re-ask skipped {s.reask_skipped_low_fit} (low fit)")
    print(grounding_line("grounding, shown   ", s.grounding_shown))
    for label, c in (("all", s.claims_all), ("shown", s.claims_shown)):
        print(f"  claims, {label:5}: {c.kept} kept, {c.third_person} say 'candidate', "
              f"{c.over_15_words} are 15+ words")
    print(f"  same-company jobs skipped in the top {len(result.matches)}: {s.company_capped}")
    print(f"  reliability: {s.llm_structured_calls}/{s.llm_calls} calls schema-enforced, "
          f"{s.batch_fallbacks} batch(es) re-run one job at a time ({s.fallback_jobs} jobs), "
          f"jobs lost {s.jobs_lost}; model {result.model}")
    print(f"  tokens {s.prompt_tokens} in / {s.completion_tokens} out, LLM time {s.llm_latency_ms / 1000:.1f}s, "
          f"wall {seconds:.1f}s, run #{result.run_id}")
    for d in s.near_duplicates_collapsed:
        print(f"  = collapsed near-duplicate: {d['title']} (kept {d['kept_title']})")
    for d in s.dealbreaker_dropped:
        print(f"  x dropped by dealbreaker {d['rule']!r}: {d['title']} - {d['company']}")
    if not result.matches:
        print("\n  (no job had 2+ grounded reasons)")
    for i, m in enumerate(result.matches, 1):
        h = m.hit
        where = h.group_locations or h.location or "?"
        years = f", {h.min_years_exp}+ yrs" if h.min_years_exp is not None else ""
        label = "  [LOW CONFIDENCE: shown because fewer than 3 confident matches]" if m.low_confidence else ""
        print(f"\n  {i}. {display_title(h.title, h.group_locations or h.location, h.country)} - {h.company}{label}")
        print(f"     {where}{' (remote)' if h.is_remote else ''} | {h.seniority}{years} | fit {m.fit_score:g}/10"
              f" | retrieval t{h.text_rank or '-'}/v{h.vector_rank or '-'}"
              f"{' | re-asked' if m.reasked else ''}{' | cached' if m.from_cache else ''}")
        if h.url:
            print(f"     {h.url}")
        for r in m.reasons:
            via = f"[{r.profile_match}] " if r.profile_match else ""
            print(_wrap(f"+ {via}{r.claim}", "     "))
            tag = "" if r.match == "exact" else f"  [fuzzy {r.similarity:.2f}]"
            print(_wrap(f'"{r.quote}"{tag}', "         "))
        for c in m.concerns:
            print(_wrap(f"! {c}", "     "))
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", type=int, choices=range(1, len(PROFILES) + 1), help="run one profile (1-based)")
    parser.add_argument("--no-cache", action="store_true", help="ignore and do not write the LLM cache")
    parser.add_argument("--prompt-version", default=PROMPT_VERSION, choices=sorted(PROMPT_SPECS))
    parser.add_argument("--rerank-model", help="override LLM_MODEL_RERANK, e.g. openai/gpt-oss-20b")
    parser.add_argument("--rerank-n", type=int, help="jobs to re-rank (default RERANK_N)")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every LLM call")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    if settings.llm_provider == "fake":
        print("LLM_PROVIDER=fake: set LLM_PROVIDER=gemini or groq and the matching API key in .env")
        return 2
    migrate(settings.database_url)
    if args.rerank_model:
        settings = settings.model_copy(update={"llm_model_rerank": args.rerank_model})
    llm = get_llm(settings, "rerank", recorder=DbUsageRecorder(settings.database_url))
    embedder = get_embedder(settings)
    print(f"LLM: {settings.llm_provider} / {llm.model_name}")

    total, total_shown = GroundingStats(), GroundingStats()
    profiles = [PROFILES[args.only - 1]] if args.only else PROFILES
    with get_connection(settings.database_url, autocommit=True) as conn:
        for profile in profiles:
            start = time.perf_counter()
            result = match_profile(conn, embedder, llm, profile, use_cache=not args.no_cache,
                                   rerank_n=args.rerank_n or settings.rerank_n,
                                   batch_size=settings.rerank_batch_size,
                                   prompt_version=args.prompt_version)
            print_result(profile, result, time.perf_counter() - start)
            total.add(result.stats.grounding)
            total_shown.add(result.stats.grounding_shown)

    print("=" * 100)
    print("TOTAL")
    print(grounding_line("grounding, all jobs", total))
    print(grounding_line("grounding, shown   ", total_shown))
    for ex in total.examples_dropped[:5]:
        print(f"  dropped e.g. {ex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
