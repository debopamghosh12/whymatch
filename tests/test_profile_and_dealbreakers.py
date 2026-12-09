import pytest
from pydantic import ValidationError

from app.matching.dealbreakers import find_dealbreaker
from app.profile import MinPay, Profile
from app.retrieval.hybrid import SearchFilters


def _profile(**kw):
    base = dict(target_roles=["backend engineer"], skills=["Python", "FastAPI"], countries=["in"],
                seniority=["intern", "entry"])
    return Profile(**{**base, **kw})


def test_profile_to_query_and_filters():
    p = _profile(remote_ok=True, years_exp=0.5, dealbreakers=["company:Acme", "night shift"])
    assert p.query_text() == "backend engineer Python FastAPI"
    assert p.search_filters() == SearchFilters(
        countries=["IN"], remote_ok=True, seniority=["intern", "entry"], include_stretch_roles=True,
        functions=["engineering", "data_ml"], max_years_exp=2, exclude_companies=["Acme"],
    )
    assert not _profile(seniority=["senior"]).search_filters().include_stretch_roles


def test_profile_hash_stable_and_sensitive():
    assert _profile().profile_hash() == _profile().profile_hash()
    assert _profile().profile_hash() != _profile(skills=["Python"]).profile_hash()
    assert len(_profile().profile_hash()) == 32


def test_profile_validation():
    with pytest.raises(ValidationError):
        Profile(target_roles=[])
    with pytest.raises(ValidationError):
        _profile(countries=["IND"])
    with pytest.raises(ValidationError):
        _profile(seniority=["ceo"])
    assert _profile(skills=[" Go ", ""]).skills == ["Go"]


def test_profile_describe_mentions_pay_and_dealbreakers():
    text = _profile(min_pay=MinPay(amount=1_200_000), dealbreakers=["unpaid"], notes="Kolkata").describe()
    assert "Minimum pay: INR 1,200,000 per year" in text
    assert "Dealbreakers: No unpaid" in text and "Notes: Kolkata" in text


@pytest.mark.parametrize(
    ("rules", "title", "company", "description", "hit"),
    [
        (["night shift"], "Support Engineer", "Acme", "- Rotational night shifts required", "night shift"),
        (["night shift"], "Night Shift Engineer", "Acme", "", "night shift"),
        (["night shift"], "Engineer", "Acme", "- No night shifts, ever", None),  # negated line
        (["unpaid"], "Intern", "Acme", "This is an unpaid internship.", "unpaid"),
        (["unpaid"], "Intern", "Acme", "Paid internship with stipend.", None),
        (["service agreement"], "SDE", "Acme", "Candidates sign a 2-year service agreement", "service agreement"),
        (["title:sales"], "Sales Engineer", "Acme", "", "title:sales"),
        (["title:sales"], "Backend Engineer", "Acme", "Work with our sales team", None),  # title only
        (["company:acme"], "Backend Engineer", "ACME", "", "company:acme"),
        (["company:acme"], "Backend Engineer", "Acme Labs", "", None),
        (["java"], "Engineer", "Acme", "We use JavaScript", None),  # whole words
        ([], "Engineer", "Acme", "anything", None),
    ],
)
def test_dealbreakers(rules, title, company, description, hit):
    found = find_dealbreaker(rules, title=title, company=company, description=description)
    assert (found.rule if found else None) == hit
