import pytest

from app.ingest.geo import infer_country, normalize_country_value, resolve_country
from app.ingest.normalize import detect_remote


@pytest.mark.parametrize(
    "location",
    [
        "Bangalore", "Bengaluru, Karnataka", "Gurgaon", "Gurugram, Haryana", "Bombay",
        "Mumbai", "Noida", "Pune", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad",
        "New Delhi", "India", "Remote - India", "Remote (India)", "Chennai, IN",
        "bengaluru",  # case-insensitive names
    ],
)
def test_indian_cities_and_aliases(location):
    assert infer_country(location) == "IN"


def test_remote_india_is_in_and_remote():
    loc = "Remote (India)"
    assert infer_country(loc) == "IN"
    assert detect_remote(loc, "Backend Engineer", "") is True


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("Remote - US", "US"),
        ("San Francisco, CA", "US"),
        ("New York, NY", "US"),
        ("London, England", "GB"),
        ("Remote - UK", "GB"),
        ("Dublin, Ireland", "IE"),
        ("Toronto, Canada", "CA"),
        ("Albuquerque, New Mexico", "US"),  # not Mexico
        ("Remote - Canada; Remote - US", "CA"),  # first mention wins
        ("San Francisco; Bengaluru", "IN"),  # India wins when present
    ],
)
def test_other_countries(location, expected):
    assert infer_country(location) == expected


@pytest.mark.parametrize(
    "location",
    [None, "", "Remote", "Anywhere", "Indianapolis, Indiana", "Remote in US-friendly hours".lower(),
     "Distributed", "Hybrid"],
)
def test_no_false_india(location):
    assert infer_country(location) != "IN"


def test_lowercase_in_is_not_india():
    assert infer_country("Work remotely in any timezone") is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("IN", "IN"), ("in", "IN"), ("US", "US"), ("UK", "GB"), ("India", "IN"),
     ("United States", "US"), ("  ", None), (None, None), ("Narnia", None)],
)
def test_normalize_country_value(value, expected):
    assert normalize_country_value(value) == expected


def test_resolve_india_text_beats_structured_hq():
    # Ashby address is often the HQ; the location says where the role is.
    assert resolve_country("Remote (India)", structured="United States") == "IN"


def test_resolve_structured_beats_other_text():
    assert resolve_country("Bangalore", structured="IN") == "IN"
    assert resolve_country("Remote", structured="IN") == "IN"
    assert resolve_country("London", structured="US") == "US"


def test_resolve_falls_back_to_text_then_extra_texts():
    assert resolve_country("Toronto", structured=None) == "CA"
    assert resolve_country("Remote", fallback_texts=[None, "Bengaluru, Karnataka, India"]) == "IN"
    assert resolve_country("Remote") is None
