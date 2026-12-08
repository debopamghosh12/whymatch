"""Profile -> top matches with grounded reasons.

  1. profile -> query text + hard filters (Profile.search_filters)
  2. hybrid search, top `candidates` (30)
  3. drop jobs hitting a keyword dealbreaker
  4. LLM re-rank the first `rerank_n` (20) survivors in batches of `batch_size` (5);
     cached per (profile_hash, job_id, prompt_version)
  5. ground every reason's quote in the description; a job with < 2 grounded reasons
     is re-asked once on its own
  6. jobs with >= 2 grounded reasons, by fit_score (then hybrid score) -> top `top_k`

An LLM failure on a batch drops that batch's jobs from this run (counted), it never
fails the whole run. A run is recorded in match_runs with its stats.
"""

from __future__ import annotations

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
from app.matching.grounding import GroundedReason, GroundingStats, JobText, ground_reasons
from app.matching.schemas import JobAssessment, RerankBatch
from app.profile import Profile
from app.retrieval.hybrid import SearchHit, hybrid_search, prepare_query

logger = logging.getLogger(__name__)

PROMPT_VERSION = "rerank_v1"
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
MIN_GROUNDED = 2
MAX_JOB_CHARS = 3000  # description text shown to the LLM per job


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


@dataclass
class MatchStats:
    retrieved: int = 0
    dealbreaker_dropped: list[dict] = field(default_factory=list)
    reranked: int = 0
    cache_hits: int = 0
    llm_calls: int = 0
    llm_failed_batches: int = 0
    llm_missing_jobs: int = 0  # asked about, but absent from the LLM's reply
    eligible: int = 0  # jobs with >= MIN_GROUNDED grounded reasons
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_latency_ms: int = 0
    grounding: GroundingStats = field(default_factory=GroundingStats)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["grounding"] = self.grounding.as_dict()
        return d


@dataclass
class MatchResult:
    run_id: int | None
    profile_hash: str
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


def _job_block(c: Candidate) -> str:
    h = c.hit
    level = h.seniority + (f", asks {h.min_years_exp}+ years" if h.min_years_exp is not None else "")
    return "\n".join([
        f'<job id="{h.id}">',
        f"Title: {h.title}",
        f"Company: {h.company}",
        f"Location: {h.group_locations or h.location or 'not stated'}" + (" (remote)" if h.is_remote else ""),
        f"Detected level: {level}",
        "Job text:",
        trim_description(c.description),
        "</job>",
    ])


def build_prompt(profile: Profile, batch: list[Candidate], templates: tuple[Template, Template],
                 failed_quotes: list[str] | None = None) -> str:
    main, retry = templates
    prompt = main.substitute(
        profile=profile.describe(),
        job_count=len(batch),
        jobs="\n\n".join(_job_block(c) for c in batch),
        job_ids=", ".join(str(c.id) for c in batch),
    )
    if failed_quotes is not None:
        failed = "\n".join(f'- "{q}"' for q in failed_quotes) or "- (no usable quotes were given)"
        prompt += retry.substitute(failed=failed)
    return prompt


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
) -> MatchResult:
    if not conn.autocommit:
        raise ValueError("match_profile needs an autocommit connection (it writes cache rows)")
    templates = load_prompt(prompt_version)
    stats = MatchStats()
    calls_before = len(getattr(llm, "calls", []))
    phash = profile.profile_hash()
    filters = profile.search_filters()
    query = profile.query_text()

    # 1-2. retrieve
    hits = hybrid_search(conn, embedder, query, filters, limit=candidates)
    stats.retrieved = len(hits)
    texts = _load_jobs(conn, [h.id for h in hits])

    # 3. dealbreakers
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
    pool = pool[:rerank_n]
    stats.reranked = len(pool)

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
        assessments.update(_ask(llm, build_prompt(profile, batch, templates), batch, stats))

    # 5. ground, re-ask once when < MIN_GROUNDED
    scored: list[Match] = []
    fresh: list[tuple[JobAssessment, str]] = []
    for c in pool:
        a = assessments.get(c.id)
        if a is None:
            continue
        text = JobText(c.description)
        grounded, _ = ground_reasons(text, a.reasons, stats.grounding)
        reasked = False
        if len(grounded) < MIN_GROUNDED and c.id not in cached_ids:
            reasked = True
            stats.grounding.jobs_reasked += 1
            failed = [r.quote for r in a.reasons if not text.check(r.quote).ok]
            again = _ask(llm, build_prompt(profile, [c], templates, failed_quotes=failed), [c], stats).get(c.id)
            if again is not None:
                regrounded, _ = ground_reasons(text, again.reasons, stats.grounding)
                if len(regrounded) > len(grounded):
                    grounded, a = regrounded, again
            if len(grounded) >= MIN_GROUNDED:
                stats.grounding.jobs_recovered += 1
        if c.id not in cached_ids:
            fresh.append((a, c.content_hash))
        if len(grounded) >= MIN_GROUNDED:
            stats.eligible += 1
            scored.append(Match(c.hit, a.fit_score, grounded, [x.strip() for x in a.concerns if x.strip()],
                                from_cache=c.id in cached_ids, reasked=reasked))

    model = getattr(llm, "model_name", "unknown")
    if use_cache and fresh:
        cache_put(conn, phash, prompt_version, model, fresh)

    # 6. rank
    scored.sort(key=lambda m: (-m.fit_score, -m.hit.score, m.hit.id))
    matches = scored[:top_k]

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
        query_text=query,
        searched_as=prepare_query(query, filters).semantic,
        model=model,
        matches=matches,
        stats=stats,
    )
