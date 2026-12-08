import pytest

from app.ingest.geo import infer_country, infer_regions, lookup_place, regions_covering
from app.retrieval.hybrid import SearchFilters
from app.retrieval.query import prepare_query, text_query

IN = SearchFilters(countries=["IN"])


@pytest.mark.parametrize(
    ("query", "filters", "semantic", "text_all", "text_required"),
    [
        # filter words removed from both arms
        ("python backend intern india", SearchFilters(countries=["IN"], seniority=["intern", "entry"]),
         "python backend", "python or backend", "python or backend"),
        ("react frontend remote", SearchFilters(countries=["IN"], remote_ok=True, remote_only=True),
         "react frontend", "react or frontend", "react or frontend"),
        ("backend jobs in New Delhi", IN, "backend", "backend", "backend"),
        ("Bengaluru, golang", IN, "golang", "golang", "golang"),
        # generic words rank but don't qualify; phrases are quoted
        ("machine learning engineer bengaluru", IN,
         "machine learning engineer", '"machine learning" or engineer', '"machine learning"'),
        ("software engineer", None, "software engineer", "software or engineer", "software or engineer"),
        # without filters nothing is stripped (except noise words)
        ("python backend intern india", None,
         "python backend intern india", "python or backend or intern or india",
         "python or backend or intern or india"),
        ("remote jobs", None, "remote", "remote", "remote"),
        # a place outside the filter stays
        ("golang london", IN, "golang london", "golang or london", "golang or london"),
        # never strip everything
        ("intern", SearchFilters(seniority=["intern"]), "intern", "intern", "intern"),
        ("india", IN, "india", "india", "india"),
        # web-search syntax passes through
        ('"machine learning" -sales', None, '"machine learning" -sales', '"machine learning" -sales',
         '"machine learning" -sales'),
    ],
)
def test_prepare_query(query, filters, semantic, text_all, text_required):
    p = prepare_query(query, filters)
    assert (p.semantic, p.text_all, p.text_required) == (semantic, text_all, text_required)


def test_prepare_query_reports_removed_words():
    p = prepare_query("python intern india remote", SearchFilters(countries=["IN"], remote_ok=True,
                                                                   seniority=["intern"]))
    assert sorted(p.removed) == ["india", "intern", "remote"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("python backend intern india", "python or backend or intern or india"),
        ("c++ node.js", "c++ or node.js"),
        ('"machine learning" -sales', '"machine learning" -sales'),
        ("react or vue", "react or vue"),
        ("  ", ""),
    ],
)
def test_text_query(query, expected):
    assert text_query(query) == expected


# --- geo additions --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("location", "country", "regions"),
    [
        ("Remote - California", "US", []),
        ("Remote - Washington D.C.", "US", []),
        ("Indianapolis, Indiana", "US", []),  # "Indiana" is not India
        ("Remote, Global", None, ["global"]),
        ("Home based - Worldwide", None, ["global"]),
        ("Remote, APAC", None, ["apac"]),
        ("Europe", None, ["europe"]),
        ("Home Based - Americas; Home based - EMEA", None, ["emea", "americas"]),
        ("Remote, AMER", None, ["americas"]),
        ("Remote (India)", "IN", []),
        ("Remote", None, []),
        ("Remote - AZ; Remote - FL; Remote - TX", "US", []),
        ("Remote - DC", "US", []),
        ("Remote, CA", "US", []),  # after "Remote", CA is California
        ("Toronto, CA", "CA", []),
        ("Remote - IN", "IN", []),  # India, not Indiana
        ("Remote - Georgia", None, []),  # state or country: left unknown
        ("Greece", "GR", []),
        ("Zagreb, HRV", "HR", []),
        ("Remote - Luxembourg", "LU", []),
    ],
)
def test_country_and_regions(location, country, regions):
    assert infer_country(location) == country
    assert infer_regions(location) == regions


def test_lookup_place_is_exact():
    assert lookup_place("Bengaluru") == "IN"
    assert lookup_place("new delhi") == "IN"
    assert lookup_place("USA") == "US"
    assert lookup_place("backend india") is None
    assert lookup_place("in") is None  # codes are upper-case only


def test_regions_covering():
    assert regions_covering(["IN"]) == ["global", "apac"]
    assert regions_covering(["de"]) == ["global", "emea", "europe"]
    assert regions_covering([]) == ["global"]
