"""classify_not_found: which prompt metadata a not-found quote copies. Offline: fixture hits only."""

import pytest

from app.retrieval.hybrid import SearchHit
from evals.fabrication_check import METADATA_CATEGORIES, NOT_FOUND_CATEGORIES, classify_not_found


def hit(**kw) -> SearchHit:
    base = dict(id=1, title="Software Engineering Intern", company="Acme Robotics", location="Bangalore, India",
                group_locations=None, country="IN", is_remote=False, seniority="entry", min_years_exp=1,
                job_function="engineering", url=None, posted_at=None, ghost_score=None, score=0.5,
                text_rank=None, vector_rank=None)
    base.update(kw)
    return SearchHit(**base)


@pytest.mark.parametrize("quote, expected", [
    # v1 header lines, copied with their label
    ("Title: Software Engineering Intern", "title"),
    ("Company: Acme Robotics", "company"),
    ("Location: Bangalore, India", "location"),
    ("Detected level: entry, asks 1+ years", "detected level / years"),
    # the same metadata without the label
    ("Software Engineering Intern", "title"),
    ("Acme Robotics", "company"),
    ("Bangalore, India", "location"),
    ("entry, asks 1+ years", "detected level / years"),
    ("asks 3+ years", "detected level / years"),  # years only, even when they differ from the hit's
    # label wins even when the value is not this job's
    ("Location: London, United Kingdom", "location"),
    ("Detected level: senior", "detected level / years"),
    # job text and profile text are not metadata
    ("Write clean, testable Python in our production stack", "other"),
    ("4-7 years of experience in software development", "other"),
    ("remote also OK", "other"),
])
def test_classifies_v1_metadata(quote, expected):
    assert classify_not_found(quote, hit()) == expected


def test_remote_location_includes_the_engine_suffix():
    h = hit(location="Remote - US", is_remote=True)
    assert classify_not_found("Remote - US (remote)", h) == "location"


def test_group_locations_preferred_like_the_prompt():
    h = hit(group_locations="Bangalore HQ, Chennai Regional Office")
    assert classify_not_found("Bangalore HQ, Chennai Regional Office", h) == "location"


def test_title_matches_near_copies():
    h = hit(title="[Backend, Onsite] Software Engineering Intern")
    assert classify_not_found("[Backend, Onsite] Software Engineering Intern", h) == "title"
    assert classify_not_found("Backend Onsite Software Engineering Intern", h) == "title"  # punctuation dropped


def test_long_sentence_naming_the_company_is_not_company():
    quote = "At Acme Robotics you will build backend services for fleet telemetry"
    assert classify_not_found(quote, hit()) == "other"


def test_case_and_whitespace_do_not_matter():
    assert classify_not_found("  LOCATION:   bangalore, india ", hit()) == "location"


def test_categories_cover_metadata_then_other():
    assert NOT_FOUND_CATEGORIES[-1] == "other"
    assert set(METADATA_CATEGORIES) == {"location", "detected level / years", "title", "company"}
