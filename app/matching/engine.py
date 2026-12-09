"""Profile -> top matches with grounded reasons.

  1. profile -> query text + hard filters (Profile.search_filters)
  2. hybrid search, top `candidates` (30)
  3. drop jobs hitting a keyword dealbreaker, and collapse near-identical postings of
     the same company (e.g. "SDE Intern" and "SDE I" with the same text)
  4. LLM re-rank the first `rerank_n` (20) survivors in batches of `batch_size` (5);
     cached per (profile_hash, job_id, prompt_version)
  5. ground every reason's quote in the description (stats for all jobs and, separately,
     for the shown ones: reasons on fit 1-2 jobs are never seen); a job with < 2 grounded reasons
     is re-asked once on its own (unless its fit is already below LOW_FIT)
  6. jobs with >= 2 grounded reasons, by fit_score (then hybrid score). Jobs below
     LOW_FIT are low_confidence and only fill the top `top_k` when fewer than `top_k`
     confident matches exist.

An LLM failure on a batch drops that batch's jobs from this run (counted), it never
fails the whole run. A run is recorded in match_runs with its stats.
"""

from __future__ import annotations

import html
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from string import Template

import psycopg
from psycopg.types.json import Jsonb

from app.embeddings.base import Embedder
from app.llm.base import LLMClient, LLMError
from app.matching.cache import cache_get, cache_put
from app.matching.dealbreakers import find_dealbreaker
from app.matching.grounding import GroundedReason, GroundingStats, JobText, ground_reasons, normalize_text
from app.matching.schemas import JobAssessment, RerankBatch
from app.profile import Profile
from app.retrieval.hybrid import SearchHit, hybrid_search, prepare_query

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
PROMPT_VERSION = "rerank_v2"
MIN_GROUNDED = 2
LOW_FIT = 5.0  # fit below this is low confidence
MAX_JOB_CHARS = 3000  # description text shown to the LLM per job
NEAR_DUPLICATE_JACCARD = 0.7  # same company, this share of identical lines -> one posting


@dataclass(frozen=True)
class PromptSpec:
    job_block: str  # "headers" (v1: Title/Company lines) | "attributes" (v2: metadata in the tag)
    require_profile_match: bool


PROMPT_SPECS = {
    "rerank_v1": PromptSpec(job_block="headers", require_profile_match=False),
    "rerank_v2": PromptSpec(job_block="attributes", require_profile_match=True),
}


@dataclass
class Candidate:
    hit: SearchHit
    description: str
    content_hash: str

    @property
    def id(self) -> int:
        return self.hit.id


@dataclass
class Match:
    hit: SearchHit
    fit_score: float
    reasons: list[GroundedReason]
    concerns: list[str]
    from_cache: bool
    reasked: bool
    low_confidence: bool = False


@dataclass
class MatchStats:
    retrieved: int = 0
    dealbreaker_dropped: list[dict] = field(default_factory=list)
    near_duplicates_collapsed: list[dict] = field(default_factory=list)
    reranked: int = 0
    cache_hits: int = 0
    llm_calls: int = 0
    llm_failed_batches: int = 0
    llm_missing_jobs: int = 0  # asked about, but absent from the LLM's reply
    eligible: int = 0  # jobs with >= MIN_GROUNDED grounded reasons
    eligible_confident: int = 0
    low_confidence_shown: int = 0
    reask_skipped_low_fit: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_latency_ms: int = 0
    grounding: GroundingStats = field(default_factory=GroundingStats)  # every re-ranked job
    grounding_shown: GroundingStats = field(default_factory=GroundingStats)  # returned matches only

    def as_dict(self) -> dict:
        d = asdict(self)
        d["grounding"] = self.grounding.as_dict()
        d["grounding_shown"] = self.grounding_shown.as_dict()
        return d


@dataclass
class MatchResult:
    run_id: int | None
    profile_hash: str
    prompt_version: str
    query_text: str
    searched_as: str
    model: str
    matches: list[Match]
    stats: MatchStats


def load_prompt(version: str = PROMPT_VERSION) -> tuple[Template, Template]:
    main = (PROMPTS_DIR / f"{version}.txt").read_text(encoding="utf-8")
    retry = (PROMPTS_DIR / f"{version}_retry.txt").read_text(encoding="utf-8")
    return Template(main), Template(retry)


def trim_description(text: str, max_chars: int = MAX_JOB_CHARS) -> str:
    lines, total = [], 0
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if total + len(line) > max_chars and lines:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


def _level(h: SearchHit) -> str:
    return h.seniority + (f", asks {h.min_years_exp}+ years" if h.min_years_exp is not None else "")


def _where(h: SearchHit) -> str:
    return (h.group_locations or h.location or "not stated") + (" (remote)" if h.is_remote else "")


def _job_block(c: Candidate, style: str) -> str:
    h = c.hit
    if style == "attributes":
        def attr(value: str) -> str:
            return html.escape(value, quote=True)

        return "\n".join([
            f'<job id="{h.id}" title="{attr(h.title)}" company="{attr(h.company)}" '
            f'location="{attr(_where(h))}" level="{attr(_level(h))}">',
            "QUOTABLE JOB TEXT:",
            trim_description(c.description),
            "</job>",
        ])
    return "\n".join([
        f'<job id="{h.id}">',
        f"Title: {h.title}",
        f"Company: {h.company}",
        f"Location: {_where(h)}",
        f"Detected level: {_level(h)}",
        "Job text:",
        trim_description(c.description),
        "</job>",
    ])


def build_prompt(profile: Profile, batch: list[Candidate], templates: tuple[Template, Template],
                 failed_quotes: list[str] | None = None, *, prompt_version: str = PROMPT_VERSION) -> str:
    spec = PROMPT_SPECS[prompt_version]
    main, retry = templates
    prompt = main.substitute(
        profile=profile.describe(),
        job_count=len(batch),
        jobs="\n\n".join(_job_block(c, spec.job_block) for c in batch),
        job_ids=", ".join(str(c.id) for c in batch),
    )
    if failed_quotes is not None:
        failed = "\n".join(f'- "{q}"' for q in failed_quotes) or "- (no usable quotes were given)"
        prompt += retry.substitute(failed=failed)
    return prompt


def _line_set(text: str) -> set[str]:
    return {n for n in (normalize_text(line) for line in (text or "").splitlines()) if n}


def collapse_near_duplicates(pool: list[Candidate], threshold: float = NEAR_DUPLICATE_JACCARD
                             ) -> tuple[list[Candidate], list[dict]]:
    """Same company and >= threshold of their lines identical: keep the better-ranked one."""
    kept: list[tuple[Candidate, set[str]]] = []
    dropped: list[dict] = []
    for c in pool:
        lines = _line_set(c.description)
        twin = None
        for k, k_lines in kept:
            if k.hit.company.lower() == c.hit.company.lower() and lines and k_lines:
                if len(lines & k_lines) / len(lines | k_lines) >= threshold:
                    twin = k
                    break
        if twin is None:
            kept.append((c, lines))
        else:
            dropped.append({"job_id": c.id, "title": c.hit.title, "kept_job_id": twin.id,
                            "kept_title": twin.hit.title})
    return [c for c, _ in kept], dropped


def _load_jobs(conn: psycopg.Connection, ids: list[int]) -> dict[int, tuple[str, str]]:
    rows = conn.execute("SELECT id, description, content_hash FROM jobs WHERE id = ANY(%s)", (ids,)).fetchall()
    return {r[0]: (r[1] or "", r[2]) for r in rows}


def _ask(llm: LLMClient, prompt: str, batch: list[Candidate], stats: MatchStats) -> dict[int, JobAssessment]:
    stats.llm_calls += 1
    try:
        reply = llm.generate_json(prompt, RerankBatch)
    except LLMError as exc:
        stats.llm_failed_batches += 1
        logger.warning("re-rank batch of %d failed: %s", len(batch), exc)
        return {}
    wanted = {c.id for c in batch}
    got: dict[int, JobAssessment] = {}
    for a in reply.results:
        if a.job_id in wanted and a.job_id not in got:
            got[a.job_id] = a
    stats.llm_missing_jobs += len(wanted - set(got))
    return got


def _is_low(a: JobAssessment) -> bool:
    return a.fit_score < LOW_FIT or a.low_confidence


def match_profile(
    conn: psycopg.Connection,
    embedder: Embedder,
    llm: LLMClient,
    profile: Profile,
    *,
    top_k: int = 3,
    candidates: int = 30,
    rerank_n: int = 20,
    batch_size: int = 5,
    prompt_version: str = PROMPT_VERSION,
    use_cache: bool = True,
    record_run: bool = True,
    exclude_job_ids: list[int] | None = None,
) -> MatchResult:
    if not conn.autocommit:
        raise ValueError("match_profile needs an autocommit connection (it writes cache rows)")
    if prompt_version not in PROMPT_SPECS:
        raise ValueError(f"unknown prompt version {prompt_version!r}; known: {sorted(PROMPT_SPECS)}")
    spec = PROMPT_SPECS[prompt_version]
    templates = load_prompt(prompt_version)
    stats = MatchStats()
    calls_before = len(getattr(llm, "calls", []))
    phash = profile.profile_hash()
    filters = profile.search_filters(exclude_job_ids)
    query = profile.query_text()

    # 1-2. retrieve
    hits = hybrid_search(conn, embedder, query, filters, limit=candidates)
    stats.retrieved = len(hits)
    texts = _load_jobs(conn, [h.id for h in hits])

    # 3. dealbreakers, near-duplicates
    pool: list[Candidate] = []
    for h in hits:
        description, content_hash = texts.get(h.id, ("", ""))
        hit = find_dealbreaker(profile.dealbreakers, title=h.title, company=h.company, description=description)
        if hit:
            stats.dealbreaker_dropped.append(
                {"job_id": h.id, "title": h.title, "company": h.company, "rule": hit.rule,
                 "evidence": hit.evidence})
            continue
        pool.append(Candidate(h, description, content_hash))
    pool, stats.near_duplicates_collapsed = collapse_near_duplicates(pool)
    pool = pool[:rerank_n]
    stats.reranked = len(pool)

    def prompt_for(batch: list[Candidate], failed: list[str] | None = None) -> str:
        return build_prompt(profile, batch, templates, failed, prompt_version=prompt_version)

    # 4. re-rank (cache first)
    assessments: dict[int, JobAssessment] = {}
    cached_ids: set[int] = set()
    if use_cache:
        assessments = cache_get(conn, phash, prompt_version, {c.id: c.content_hash for c in pool})
        cached_ids = set(assessments)
        stats.cache_hits = len(cached_ids)
    todo = [c for c in pool if c.id not in cached_ids]
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        assessments.update(_ask(llm, prompt_for(batch), batch, stats))

    # 5. ground, re-ask once when < MIN_GROUNDED
    def ground(text: JobText, a: JobAssessment, job_stats: GroundingStats) -> list[GroundedReason]:
        kept, _ = ground_reasons(text, a.reasons, job_stats, require_profile_match=spec.require_profile_match)
        return kept

    per_job: dict[int, GroundingStats] = {}

    scored: list[Match] = []
    fresh: list[tuple[JobAssessment, str]] = []
    for c in pool:
        a = assessments.get(c.id)
        if a is None:
            continue
        text = JobText(c.description)
        job_stats = per_job[c.id] = GroundingStats()
        grounded = ground(text, a, job_stats)
        reasked = False
        if len(grounded) < MIN_GROUNDED and c.id not in cached_ids:
            if _is_low(a):
                stats.reask_skipped_low_fit += 1  # a weak fit is not worth another call
            else:
                reasked = True
                job_stats.jobs_reasked += 1
                kept_quotes = {normalize_text(r.quote) for r in grounded}
                failed = [r.quote for r in a.reasons
                          if normalize_text(text.check(r.quote).source or r.quote) not in kept_quotes]
                again = _ask(llm, prompt_for([c], failed), [c], stats).get(c.id)
                if again is not None:
                    regrounded = ground(text, again, job_stats)
                    if len(regrounded) > len(grounded):
                        grounded, a = regrounded, again
                if len(grounded) >= MIN_GROUNDED:
                    job_stats.jobs_recovered += 1
        stats.grounding.add(job_stats)
        if c.id not in cached_ids:
            fresh.append((a, c.content_hash))
        if len(grounded) >= MIN_GROUNDED:
            stats.eligible += 1
            low = _is_low(a)
            stats.eligible_confident += not low
            scored.append(Match(c.hit, a.fit_score, grounded, [x.strip() for x in a.concerns if x.strip()],
                                from_cache=c.id in cached_ids, reasked=reasked, low_confidence=low))

    model = getattr(llm, "model_name", "unknown")
    if use_cache and fresh:
        cache_put(conn, phash, prompt_version, model, fresh)

    # 6. rank: confident first; low-confidence only to fill up to top_k
    scored.sort(key=lambda m: (-m.fit_score, -m.hit.score, m.hit.id))
    confident = [m for m in scored if not m.low_confidence]
    low = [m for m in scored if m.low_confidence]
    matches = confident[:top_k]
    if len(matches) < top_k:
        filler = low[:top_k - len(matches)]
        stats.low_confidence_shown = len(filler)
        matches += filler
    for m in matches:
        stats.grounding_shown.add(per_job[m.hit.id])

    for call in getattr(llm, "calls", [])[calls_before:]:
        stats.prompt_tokens += call.prompt_tokens or 0
        stats.completion_tokens += call.completion_tokens or 0
        stats.llm_latency_ms += call.latency_ms

    run_id = None
    if record_run:
        run_id = conn.execute(
            """INSERT INTO match_runs (profile_hash, prompt_version, model, query_text, job_ids, stats)
               VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
            (phash, prompt_version, model, query, [m.hit.id for m in matches], Jsonb(stats.as_dict())),
        ).fetchone()[0]

    return MatchResult(
        run_id=run_id,
        profile_hash=phash,
        prompt_version=prompt_version,
        query_text=query,
        searched_as=prepare_query(query, filters).semantic,
        model=model,
        matches=matches,
        stats=stats,
    )
