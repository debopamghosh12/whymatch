"""Hybrid retrieval. Offline helpers first; the rest run one SQL query on a fresh DB
with hand-placed vectors so text-only / vector-only / both cases are exact."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from app.db import get_connection
from app.embeddings.job_text import embedding_tag
from app.ingest.normalize import content_hash
from app.migrate import migrate
from app.retrieval.hybrid import SearchFilters, hybrid_search, text_query

DIM = 384


def e(*idx):
    """Unit vector along the given basis directions."""
    v = np.zeros(DIM, dtype=np.float32)
    v[list(idx)] = 1.0
    return v / np.linalg.norm(v)


class StubEmbedder:
    model_name = "stub-384"
    dim = DIM

    def __init__(self, query_vec=None):
        self.query_vec = e(0) if query_vec is None else query_vec
        self.queries: list[str] = []

    def embed_query(self, text):
        self.queries.append(text)
        return self.query_vec

    def embed_documents(self, texts):
        raise AssertionError("search must not embed documents")


# --- offline ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("python backend intern india", "python or backend or intern or india"),
        ("c++ node.js", "c++ or node.js"),
        ('"machine learning" -sales', '"machine learning" -sales'),  # operators pass through
        ("react or vue", "react or vue"),
        ("  ", ""),
    ],
)
def test_text_query(query, expected):
    assert text_query(query) == expected


def test_filters_reject_unknown_seniority():
    with pytest.raises(ValueError, match="seniority"):
        SearchFilters(seniority=["ceo"])


# --- DB ----------------------------------------------------------------------------


@pytest.fixture
def conn(fresh_db):
    migrate(fresh_db)
    with get_connection(fresh_db, autocommit=True) as c:
        yield c


_counter = iter(range(10**6))


def add_job(conn, title, description="", *, company="Acme", country="IN", location="Bengaluru",
            is_remote=False, seniority="unknown", min_years=None, ghost=0.0, active=True,
            posted_days_ago=1, embedding=None, group_id=None, duplicate_of=None,
            job_function="engineering", remote_regions=None):
    n = next(_counter)
    posted = datetime.now(UTC) - timedelta(days=posted_days_ago)
    return conn.execute(
        """
        INSERT INTO jobs (source, board, source_job_id, company, title, location, country, is_remote,
                          description, content_hash, posted_at, first_seen_at, last_seen_at, is_active,
                          seniority, min_years_exp, ghost_score, embedding, embedding_model,
                          group_id, duplicate_of, job_function, remote_regions)
        VALUES ('fake', 'fake:a', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (f"j{n}", company, title, location, country, is_remote, description,
         content_hash(company, title, description + str(n)), posted, posted, posted, active,
         seniority, min_years, ghost, embedding,
         embedding_tag(StubEmbedder.model_name) if embedding is not None else None,
         group_id, duplicate_of, job_function, remote_regions),
    ).fetchone()[0]


def ids(hits):
    return [h.id for h in hits]


@pytest.mark.db
def test_rrf_keyword_only_meaning_only_and_both(conn):
    keyword_only = add_job(conn, "Kafka Streaming Engineer", "kafka streaming with kafka connect",
                           embedding=None)  # not embedded: text arm only
    meaning_only = add_job(conn, "Data Platform Engineer", "event pipelines at scale",
                           company="Beta", embedding=e(0))  # closest vector, no query words
    both = add_job(conn, "Platform Engineer", "some kafka work", company="Gamma", embedding=e(0, 1))

    hits = hybrid_search(conn, StubEmbedder(), "kafka streaming", per_company=None)
    by_id = {h.id: h for h in hits}

    assert hits[0].id == both  # in both lists beats #1 in just one list
    assert (by_id[both].text_rank, by_id[both].vector_rank) == (2, 2)
    assert (by_id[keyword_only].text_rank, by_id[keyword_only].vector_rank) == (1, None)
    assert (by_id[meaning_only].text_rank, by_id[meaning_only].vector_rank) == (None, 1)
    assert by_id[both].score == pytest.approx(2 / 62)
    assert by_id[keyword_only].score == pytest.approx(1 / 61)
    assert by_id[meaning_only].score == pytest.approx(1 / 61)
    assert set(ids(hits[1:])) == {keyword_only, meaning_only}


@pytest.mark.db
def test_modes_disable_the_other_arm(conn):
    kw = add_job(conn, "Kafka Engineer", "kafka", embedding=None)
    vec = add_job(conn, "Data Engineer", "pipelines", company="Beta", embedding=e(0))
    stub = StubEmbedder()

    text_hits = hybrid_search(conn, stub, "kafka", mode="text")
    assert ids(text_hits) == [kw] and text_hits[0].vector_rank is None
    assert stub.queries == []  # text mode never embeds the query

    vector_hits = hybrid_search(conn, stub, "kafka", mode="vector")
    assert ids(vector_hits) == [vec] and vector_hits[0].text_rank is None


@pytest.mark.db
def test_candidate_cutoff_per_arm(conn):
    add_job(conn, "Kafka Streaming Engineer", "kafka streaming kafka", embedding=None)
    add_job(conn, "Data Platform Engineer", "pipelines", company="Beta", embedding=e(0))
    both = add_job(conn, "Platform Engineer", "kafka", company="Gamma", embedding=e(0, 1))
    hits = hybrid_search(conn, StubEmbedder(), "kafka streaming", candidates=1, per_company=None)
    assert both not in ids(hits)  # rank 2 in each arm, cut at 1


def _golang(conn, **kw):
    kw.setdefault("embedding", e(0))
    return add_job(conn, "Golang Engineer", "golang services", **kw)


def _search(conn, filters, **kw):
    kw.setdefault("per_company", None)
    return set(ids(hybrid_search(conn, StubEmbedder(), "golang", filters, limit=50, **kw)))


@pytest.mark.db
def test_always_on_filters(conn):
    ok = _golang(conn)
    inactive = _golang(conn, active=False)
    dup = _golang(conn, duplicate_of=ok)
    ghost = _golang(conn, ghost=0.6)
    borderline = _golang(conn, ghost=0.49)
    got = _search(conn, SearchFilters())
    assert got == {ok, borderline}
    assert not {inactive, dup, ghost} & got


@pytest.mark.db
def test_country_and_remote_filters(conn):
    blr = _golang(conn, country="IN")
    us = _golang(conn, country="US", location="NYC")
    remote_anywhere = _golang(conn, country=None, location="Remote", is_remote=True)
    remote_us = _golang(conn, country="US", location="Remote - US", is_remote=True)
    remote_in = _golang(conn, country="IN", location="Remote (India)", is_remote=True)

    assert _search(conn, SearchFilters(countries=["IN"])) == {blr, remote_in}
    assert _search(conn, SearchFilters(countries=["in"])) == {blr, remote_in}  # case-insensitive
    assert _search(conn, SearchFilters(countries=["IN"], remote_ok=True)) == {blr, remote_in, remote_anywhere}
    assert _search(conn, SearchFilters(countries=["IN"], remote_ok=True, remote_only=True)) == {
        remote_in, remote_anywhere}
    assert _search(conn, SearchFilters(remote_only=True)) == {remote_anywhere, remote_us, remote_in}
    assert _search(conn, SearchFilters()) == {blr, us, remote_anywhere, remote_us, remote_in}


@pytest.mark.db
def test_seniority_filter_and_unknown_flag(conn):
    intern = _golang(conn, seniority="intern")
    entry = _golang(conn, seniority="entry")
    _golang(conn, seniority="senior")
    unknown = _golang(conn, seniority="unknown")

    assert _search(conn, SearchFilters(seniority=["intern", "entry"])) == {intern, entry}
    assert _search(conn, SearchFilters(seniority=["intern", "entry"], include_unknown_seniority=True)) == {
        intern, entry, unknown}


@pytest.mark.db
def test_years_age_and_company_exclusion(conn):
    no_years = _golang(conn)
    two = _golang(conn, min_years=2)
    five = _golang(conn, min_years=5)
    old = _golang(conn, posted_days_ago=90)
    other_co = _golang(conn, company="Globex")

    assert _search(conn, SearchFilters(max_years_exp=2)) == {no_years, two, old, other_co}
    assert five not in _search(conn, SearchFilters(max_years_exp=4))
    assert old not in _search(conn, SearchFilters(max_age_days=30))
    assert _search(conn, SearchFilters(exclude_companies=["ACME"])) == {other_co}


@pytest.mark.db
def test_company_cap(conn):
    acme = [_golang(conn, embedding=e(0, i + 1)) for i in range(3)]  # all Acme
    beta = _golang(conn, company="Beta", embedding=e(0, 9))

    capped = hybrid_search(conn, StubEmbedder(), "golang", limit=10)  # default cap 2
    assert sorted(h.company for h in capped) == ["Acme", "Acme", "Beta"]
    assert beta in ids(capped)

    one = hybrid_search(conn, StubEmbedder(), "golang", limit=10, per_company=1)
    assert sorted(h.company for h in one) == ["Acme", "Beta"]

    uncapped = hybrid_search(conn, StubEmbedder(), "golang", limit=10, per_company=None)
    assert set(ids(uncapped)) == set(acme) | {beta}


@pytest.mark.db
def test_multi_location_group_shown_once(conn):
    lead = _golang(conn, location="Bengaluru")
    conn.execute("UPDATE jobs SET group_id = %s WHERE id = %s", (lead, lead))
    member = _golang(conn, location="Hyderabad", group_id=lead)

    hits = hybrid_search(conn, StubEmbedder(), "golang", limit=10, per_company=None)
    assert len(hits) == 1 and hits[0].id in {lead, member}
    assert hits[0].group_locations == "Bengaluru / Hyderabad"


@pytest.mark.db
def test_no_matches_returns_empty(conn):
    _golang(conn, country="US")
    assert hybrid_search(conn, StubEmbedder(), "golang", SearchFilters(countries=["IN"])) == []


@pytest.mark.db
def test_function_filter(conn):
    eng = _golang(conn, job_function="engineering")
    data = _golang(conn, job_function="data_ml")
    _golang(conn, job_function="sales")
    assert _search(conn, SearchFilters(functions=["engineering", "data_ml"])) == {eng, data}
    with pytest.raises(ValueError, match="function"):
        SearchFilters(functions=["hr"])


@pytest.mark.db
def test_stretch_roles_for_entry_level(conn):
    entry = _golang(conn, seniority="entry")
    stretch = _golang(conn, seniority="mid", min_years=1)
    _golang(conn, seniority="mid", min_years=3)
    _golang(conn, seniority="mid")  # no stated years: not a known stretch
    intern = _golang(conn, seniority="intern")

    assert _search(conn, SearchFilters(seniority=["entry"])) == {entry}
    assert _search(conn, SearchFilters(seniority=["entry"], include_stretch_roles=True)) == {entry, stretch}
    # only stretches from entry: an intern-only search is unchanged
    assert _search(conn, SearchFilters(seniority=["intern"], include_stretch_roles=True)) == {intern}


@pytest.mark.db
def test_remote_regions_respected(conn):
    blr = _golang(conn, country="IN")
    anywhere = _golang(conn, country=None, location="Remote", is_remote=True)
    glob = _golang(conn, country=None, location="Remote, Global", is_remote=True, remote_regions=["global"])
    apac = _golang(conn, country=None, location="Remote, APAC", is_remote=True, remote_regions=["apac"])
    _golang(conn, country=None, location="Remote, EMEA", is_remote=True, remote_regions=["emea"])
    _golang(conn, country=None, location="Americas; EMEA", is_remote=True, remote_regions=["emea", "americas"])

    assert _search(conn, SearchFilters(countries=["IN"], remote_ok=True)) == {blr, anywhere, glob, apac}


@pytest.mark.db
def test_filter_words_do_not_qualify_jobs(conn):
    """'intern india' used to match recruiting internships through the filter words alone."""
    python_job = add_job(conn, "Backend Engineer", "python services", embedding=None, seniority="entry")
    add_job(conn, "Talent Acquisition Intern", "intern in india", embedding=None, seniority="intern",
            company="Paytm")
    filters = SearchFilters(countries=["IN"], seniority=["intern", "entry"])
    hits = hybrid_search(conn, StubEmbedder(), "python backend intern india", filters, mode="text")
    assert ids(hits) == [python_job]


@pytest.mark.db
def test_generic_words_rank_but_do_not_qualify(conn):
    ml = add_job(conn, "Machine Learning Engineer", "machine learning models", embedding=None)
    add_job(conn, "Site Reliability Engineer", "engineer engineer engineer", embedding=None, company="Okta")
    add_job(conn, "Learning & Development Partner", "learning programs", embedding=None, company="Sigmoid",
            job_function="ops")
    hits = hybrid_search(conn, StubEmbedder(), "machine learning engineer", mode="text")
    assert ids(hits) == [ml]


@pytest.mark.db
def test_vector_arm_embeds_cleaned_query(conn):
    _golang(conn)
    stub = StubEmbedder()
    hybrid_search(conn, stub, "golang remote bengaluru",
                  SearchFilters(countries=["IN"], remote_ok=True), mode="vector")
    assert stub.queries == ["golang"]


@pytest.mark.db
def test_specific_terms_decide_text_order(conn):
    """A job repeating 'engineer' must not outrank one matching 'machine learning' better."""
    strong = add_job(conn, "Machine Learning Engineer", "machine learning, machine learning", embedding=None)
    weak = add_job(conn, "Staff Engineer", "engineer engineer engineer engineer; some machine learning",
                   embedding=None, company="Okta")
    hits = hybrid_search(conn, StubEmbedder(), "machine learning engineer", mode="text", per_company=None)
    assert ids(hits) == [strong, weak]
