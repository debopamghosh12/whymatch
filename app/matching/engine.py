"""Profile -> top matches with grounded reasons.

  1. profile -> query text + hard filters (Profile.search_filters)
  2. hybrid search, top `candidates` (30)
  3. drop jobs hitting a keyword dealbreaker, and collapse near-identical postings of
     the same company (e.g. "SDE Intern" and "SDE I" with the same text)
  4. LLM re-rank the first `rerank_n` (RERANK_N = 12) survivors in batches of `batch_size` (5);
     cached per (profile_hash, job_id, prompt_version, model). The LLM sees the focused job text
     (focus.py: requirements/responsibilities, ~800 tokens) for rerank_v4+. A batch that fails
     even after the LLM client's retry, or omits jobs, is re-run one job at a time, so no job is lost.
  5. ground every reason's quote in the description (stats for all jobs and, separately,
     for the shown ones: reasons on fit 1-2 jobs are never seen); a job with < 2 grounded reasons
     is re-asked once on its own (unless its fit is already below LOW_FIT)
  6. jobs with >= 2 grounded reasons, by fit_score (then hybrid score), at most one per
     company (MAX_PER_COMPANY_SHOWN; retrieval keeps 2 per company). Jobs below
     LOW_FIT are low_confidence and only fill the top `top_k` when fewer than `top_k`
     confident matches exist.

An LLM failure never fails the whole run; a job only goes unassessed if its own
one-job call fails too (counted as jobs_lost). A run is recorded in match_runs with its
stats, including the pool order (pool_ids) used to pick the rerank_n cut.
"""

from __future__ import annotations

import html
import re
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from string import Template

import psycopg
from psycopg.types.json import Jsonb

from app.embeddings.base import Embedder
from app.llm.base import LLMAbort, LLMClient, LLMError, LLMQuotaExhausted
from app.matching.cache import cache_get, cache_put
from app.matching.dealbreakers import find_dealbreaker
from app.display import display_title
from app.ingest.companies import squash
from app.matching.focus import focus_description
from app.matching.grounding import GroundedReason, GroundingStats, JobText, ground_reasons, normalize_text
from app.matching.schemas import JobAssessment, RerankBatch
from app.profile import Profile
from app.retrieval.hybrid import SearchHit, hybrid_search, prepare_query

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
PROMPT_VERSION = "rerank_v4"
RERANK_N = 12  # jobs re-ranked per run (see scripts/rerank_depth.py for why 12)
MAX_PER_COMPANY_SHOWN = 1  # retrieval keeps 2 per company; the final list shows 1
MIN_GROUNDED = 2
LOW_FIT = 5.0  # fit below this is low confidence
MAX_JOB_CHARS = 3000  # description text shown to the LLM per job (v1-v3)
NEAR_DUPLICATE_JACCARD = 0.7  # same company, this share of identical lines -> one posting


@dataclass(frozen=True)
class PromptSpec:
    job_block: str  # "headers" (v1: Title/Company lines) | "attributes" (v2: metadata in the tag)
    require_profile_match: bool
    template: str | None = None  # prompt file name if not the version itself
    focused: bool = False  # job text = focus_description (v4) instead of the first MAX_JOB_CHARS
    eligibility: bool = False  # focused text also keeps who-may-apply lines (degree, graduation year) (v5)


PROMPT_SPECS = {
    "rerank_v1": PromptSpec(job_block="headers", require_profile_match=False),
    "rerank_v2": PromptSpec(job_block="attributes", require_profile_match=True),
    "rerank_v3": PromptSpec(job_block="attributes", require_profile_match=True),  # 2nd person, real concerns
    # v4: v3 wording; the LLM sees only requirement/responsibility text (~800 tokens/job), titles
    # without a repeated "(City, Country)"
    "rerank_v4": PromptSpec(job_block="attributes", require_profile_match=True, template="rerank_v3", focused=True),
    # v5: v4 + education/eligibility requirements (degree level, graduation window) as an allowed concern
    "rerank_v5": PromptSpec(job_block="attributes", require_profile_match=True, focused=True, eligibility=True),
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


CLAIM_MAX_WORDS = 15
_THIRD_PERSON = re.compile(r"\b(the )?candidate'?s?\b", re.I)


@dataclass
class ClaimStyle:
    """How the kept reasons' claims read (rerank_v3 asks for 2nd person, < 15 words)."""
    kept: int = 0
    third_person: int = 0  # says "candidate"
    over_15_words: int = 0

    def add(self, reasons) -> None:
        for r in reasons:
            self.kept += 1
            self.third_person += bool(_THIRD_PERSON.search(r.claim))
            self.over_15_words += len(r.claim.split()) >= CLAIM_MAX_WORDS


@dataclass
class MatchStats:
    retrieved: int = 0
    dealbreaker_dropped: list[dict] = field(default_factory=list)
    near_duplicates_collapsed: list[dict] = field(default_factory=list)
    reranked: int = 0
    cache_hits: int = 0
    llm_calls: int = 0
    llm_failed_batches: int = 0  # calls that failed even after the client's JSON retry
    llm_missing_jobs: int = 0  # asked about, but absent from the LLM's reply
    llm_structured_calls: int = 0  # calls where the provider enforced the JSON schema
    batch_fallbacks: int = 0  # batches re-run one job at a time
    fallback_jobs: int = 0  # jobs re-asked alone because their batch failed / skipped them
    jobs_lost: int = 0  # re-ranked jobs with no assessment at all (target: 0)
    pool_ids: list[int] = field(default_factory=list)  # candidate order before the rerank_n cut
    new_candidates: int = 0  # jobs sent to the LLM (uncached among the first rerank_n)
    llm_skipped: bool = False  # nothing new to assess: no LLM call at all
    reask_skipped_quota: int = 0
    models_used: dict[str, int] = field(default_factory=dict)  # successful calls per model
    eligible: int = 0  # jobs with >= MIN_GROUNDED grounded reasons
    eligible_confident: int = 0
    low_confidence_shown: int = 0
    company_capped: int = 0  # good matches skipped: their company was already in the top list
    reask_skipped_low_fit: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_latency_ms: int = 0
    grounding: GroundingStats = field(default_factory=GroundingStats)  # every re-ranked job
    grounding_shown: GroundingStats = field(default_factory=GroundingStats)  # returned matches only
    claims_all: ClaimStyle = field(default_factory=lambda: ClaimStyle())  # kept reasons, eligible jobs
    claims_shown: ClaimStyle = field(default_factory=lambda: ClaimStyle())

    def as_dict(self) -> dict:
        d = asdict(self)
        d["grounding"] = self.grounding.as_dict()
        d["grounding_shown"] = self.grounding_shown.as_dict()
        d["claims_all"] = asdict(self.claims_all)
        d["claims_shown"] = asdict(self.claims_shown)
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
    ranked: list[Match] = field(default_factory=list)  # every eligible job, best first (evals)


def load_prompt(version: str = PROMPT_VERSION) -> tuple[Template, Template]:
    spec = PROMPT_SPECS.get(version)
    name = spec.template if spec and spec.template else version
    main = (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")
    retry = (PROMPTS_DIR / f"{name}_retry.txt").read_text(encoding="utf-8")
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


def _job_block(c: Candidate, spec: PromptSpec) -> str:
    h = c.hit
    if spec.job_block == "attributes":
        def attr(value: str) -> str:
            return html.escape(value, quote=True)

        title = display_title(h.title, h.group_locations or h.location, h.country) if spec.focused else h.title
        text = (focus_description(c.description, keep_eligibility=spec.eligibility) if spec.focused
                else trim_description(c.description))
        return "\n".join([
            f'<job id="{h.id}" title="{attr(title)}" company="{attr(h.company)}" '
            f'location="{attr(_where(h))}" level="{attr(_level(h))}">',
            "QUOTABLE JOB TEXT:",
            text,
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
        jobs="\n\n".join(_job_block(c, spec) for c in batch),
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


def _ask(llm: LLMClient, prompt: str, batch: list[Candidate], stats: MatchStats,
         answered_by: dict[int, str] | None = None) -> dict[int, JobAssessment]:
    stats.llm_calls += 1
    try:
        reply = llm.generate_json(prompt, RerankBatch)
    except (LLMQuotaExhausted, LLMAbort):
        raise  # every model's daily quota is gone (or a replay is incomplete): stop, no fallback, no retry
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
    if answered_by is not None:
        model = getattr(llm, "last_model", None) or getattr(llm, "model_name", "unknown")
        answered_by.update({job_id: model for job_id in got})
    return got


def rerank(llm: LLMClient, todo: list[Candidate], batch_size: int, prompt_for, stats: MatchStats,
           out: dict[int, JobAssessment] | None = None, answered_by: dict[int, str] | None = None,
           ) -> dict[int, JobAssessment]:
    """Assess every job in `todo`; jobs a batch call fails on or leaves out are re-asked one at a time.
    Results go into `out` as they arrive, so a quota stop mid-way keeps what was already answered."""
    out = {} if out is None else out
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        out.update(_ask(llm, prompt_for(batch), batch, stats, answered_by))
        missing = [c for c in batch if c.id not in out]
        if missing and len(batch) > 1:
            stats.batch_fallbacks += 1
            stats.fallback_jobs += len(missing)
            logger.warning("re-asking %d job(s) one at a time after a failed/partial batch", len(missing))
            for c in missing:
                out.update(_ask(llm, prompt_for([c]), [c], stats, answered_by))
    stats.jobs_lost = sum(c.id not in out for c in todo)
    return out


def _cache_by_model(conn, phash: str, prompt_version: str, entries: list[tuple[JobAssessment, str]],
                    answered_by: dict[int, str], default_model: str) -> None:
    by_model: dict[str, list[tuple[JobAssessment, str]]] = {}
    for a, h in entries:
        by_model.setdefault(answered_by.get(a.job_id, default_model), []).append((a, h))
    for m, rows in by_model.items():
        cache_put(conn, phash, prompt_version, m, rows)


def pick_top(scored: list[Match], top_k: int, per_company: int = MAX_PER_COMPANY_SHOWN) -> tuple[list[Match], int]:
    """Best `top_k` from fit-sorted matches: confident ones first, low-confidence only to fill,
    at most `per_company` per company. Returns (matches, jobs skipped for the company cap)."""
    picked: list[Match] = []
    per: dict[str, int] = {}
    capped = 0
    for pool in ([m for m in scored if not m.low_confidence], [m for m in scored if m.low_confidence]):
        for m in pool:
            if len(picked) >= top_k:
                break
            key = squash(m.hit.company)
            if per.get(key, 0) >= per_company:
                capped += 1
                continue
            per[key] = per.get(key, 0) + 1
            picked.append(m)
    return picked, capped


def build_pool(conn: psycopg.Connection, embedder: Embedder, profile: Profile, stats: MatchStats, *,
               candidates: int = 30, exclude_job_ids: list[int] | None = None) -> list[Candidate]:
    """Steps 1-3: hybrid search, keyword dealbreakers, same-company near-duplicates.
    The result is in retrieval order (what the rerank_n cut is taken from)."""
    hits = hybrid_search(conn, embedder, profile.query_text(), profile.search_filters(exclude_job_ids),
                         limit=candidates)
    stats.retrieved = len(hits)
    texts = _load_jobs(conn, [h.id for h in hits])
    pool: list[Candidate] = []
    for h in hits:
        description, content_hash = texts.get(h.id, ("", ""))
        hit = find_dealbreaker(profile.dealbreakers, title=h.title, company=h.company, description=description,
                               location=h.group_locations or h.location, is_remote=h.is_remote)
        if hit:
            stats.dealbreaker_dropped.append(
                {"job_id": h.id, "title": h.title, "company": h.company, "rule": hit.rule,
                 "evidence": hit.evidence})
            continue
        pool.append(Candidate(h, description, content_hash))
    pool, stats.near_duplicates_collapsed = collapse_near_duplicates(pool)
    stats.pool_ids = [c.id for c in pool]
    return pool


def _is_low(a: JobAssessment) -> bool:
    return a.fit_score < LOW_FIT or a.low_confidence


def rank_pool(
    llm: LLMClient,
    profile: Profile,
    full_pool: list[Candidate],
    stats: MatchStats,
    *,
    conn: psycopg.Connection | None = None,
    top_k: int = 3,
    rerank_n: int = RERANK_N,
    batch_size: int = 5,
    prompt_version: str = PROMPT_VERSION,
    use_cache: bool = True,
    incremental: bool = False,
) -> tuple[list[Match], list[Match]]:
    """Steps 4-6 on an already built pool (retrieval order): re-rank, ground, pick the top.
    Returns (shown matches, every eligible match best first). Needs `conn` only for the cache;
    evals call it with a frozen pool and use_cache=False."""
    if use_cache and conn is None:
        raise ValueError("use_cache needs a connection")
    spec = PROMPT_SPECS[prompt_version]
    templates = load_prompt(prompt_version)
    calls_before = len(getattr(llm, "calls", []))
    phash = profile.profile_hash()
    head = full_pool[:rerank_n]

    def prompt_for(batch: list[Candidate], failed: list[str] | None = None) -> str:
        return build_prompt(profile, batch, templates, failed, prompt_version=prompt_version)

    # 4. re-rank (cache first)
    assessments: dict[int, JobAssessment] = {}
    cached_ids: set[int] = set()
    model = getattr(llm, "model_name", "unknown")
    models = list(getattr(llm, "models", [model]))  # a fallback chain: any of its models' entries count
    looked_up = full_pool if incremental else head
    if use_cache:
        assessments = cache_get(conn, phash, prompt_version, {c.id: c.content_hash for c in looked_up},
                                models=models)
        cached_ids = set(assessments)
        stats.cache_hits = len(cached_ids)
    todo = [c for c in head if c.id not in cached_ids]
    pool = [c for c in full_pool if c.id in cached_ids or c in todo] if incremental else head
    stats.reranked = len(pool)
    stats.new_candidates = len(todo)
    stats.llm_skipped = not todo
    answered_by: dict[int, str] = {}
    try:
        rerank(llm, todo, batch_size, prompt_for, stats, out=assessments, answered_by=answered_by)
    except LLMQuotaExhausted:
        if use_cache:  # keep what was answered: the retry only asks for the rest
            done = [(assessments[c.id], c.content_hash) for c in todo if c.id in assessments]
            _cache_by_model(conn, phash, prompt_version, done, answered_by, model)
        raise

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
                try:
                    again = _ask(llm, prompt_for([c], failed), [c], stats, answered_by).get(c.id)
                except LLMQuotaExhausted:
                    again = None  # keep the first answer; the run still has its assessments
                    stats.reask_skipped_quota += 1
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

    if use_cache and fresh:
        _cache_by_model(conn, phash, prompt_version, fresh, answered_by, model)

    # 6. rank: confident first; low-confidence only to fill up to top_k; one job per company
    scored.sort(key=lambda m: (-m.fit_score, -m.hit.score, m.hit.id))
    matches, stats.company_capped = pick_top(scored, top_k)
    stats.low_confidence_shown = sum(m.low_confidence for m in matches)
    for m in scored:
        stats.claims_all.add(m.reasons)
    for m in matches:
        stats.grounding_shown.add(per_job[m.hit.id])
        stats.claims_shown.add(m.reasons)

    for call in getattr(llm, "calls", [])[calls_before:]:
        stats.prompt_tokens += call.prompt_tokens or 0
        stats.completion_tokens += call.completion_tokens or 0
        stats.llm_latency_ms += call.latency_ms
        stats.llm_structured_calls += getattr(call, "structured", False)
        if call.ok:
            stats.models_used[call.model] = stats.models_used.get(call.model, 0) + 1

    return matches, scored


def match_profile(
    conn: psycopg.Connection,
    embedder: Embedder,
    llm: LLMClient,
    profile: Profile,
    *,
    top_k: int = 3,
    candidates: int = 30,
    rerank_n: int = RERANK_N,
    batch_size: int = 5,
    prompt_version: str = PROMPT_VERSION,
    use_cache: bool = True,
    record_run: bool = True,
    exclude_job_ids: list[int] | None = None,
    incremental: bool = False,
) -> MatchResult:
    """`incremental` (nightly): cached assessments of any pool job count, not only the first
    `rerank_n`; the LLM sees only uncached (new or changed) jobs among the first `rerank_n`,
    and isn't called at all when there are none.

    Raises LLMQuotaExhausted when every model's daily quota is used up (assessments made
    before that are cached, so a later attempt only asks for the rest)."""
    if not conn.autocommit:
        raise ValueError("match_profile needs an autocommit connection (it writes cache rows)")
    if prompt_version not in PROMPT_SPECS:
        raise ValueError(f"unknown prompt version {prompt_version!r}; known: {sorted(PROMPT_SPECS)}")
    stats = MatchStats()
    phash = profile.profile_hash()
    filters = profile.search_filters(exclude_job_ids)
    query = profile.query_text()

    # 1-3. retrieve, dealbreakers, near-duplicates
    full_pool = build_pool(conn, embedder, profile, stats, candidates=candidates, exclude_job_ids=exclude_job_ids)
    matches, scored = rank_pool(llm, profile, full_pool, stats, conn=conn, top_k=top_k, rerank_n=rerank_n,
                                batch_size=batch_size, prompt_version=prompt_version, use_cache=use_cache,
                                incremental=incremental)
    model = getattr(llm, "model_name", "unknown")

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
        ranked=scored,
    )
