"""Country detection (ISO 3166-1 alpha-2) from ATS fields and location text.

India is the product focus, so an India signal in the location text wins over
anything else: ATS "address" fields are often the company HQ even for a
"Remote (India)" role, and multi-city listings that include an Indian city
should be findable by Indian users.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_INDIA = {
    "india": "IN",
    "bangalore": "IN", "bengaluru": "IN",
    "gurgaon": "IN", "gurugram": "IN",
    "bombay": "IN", "mumbai": "IN", "navi mumbai": "IN",
    "noida": "IN", "greater noida": "IN",
    "pune": "IN",
    "hyderabad": "IN", "secunderabad": "IN",
    "chennai": "IN",
    "kolkata": "IN", "calcutta": "IN",
    "ahmedabad": "IN",
    "delhi": "IN", "new delhi": "IN", "delhi ncr": "IN",
    "kochi": "IN", "trivandrum": "IN", "thiruvananthapuram": "IN", "coimbatore": "IN",
    "jaipur": "IN", "chandigarh": "IN", "indore": "IN", "mysore": "IN", "mysuru": "IN",
}

COUNTRY_NAMES = {
    "india": "IN", "united states": "US", "united states of america": "US",
    "canada": "CA", "united kingdom": "GB", "england": "GB", "scotland": "GB", "wales": "GB",
    "northern ireland": "GB", "ireland": "IE", "germany": "DE", "france": "FR",
    "netherlands": "NL", "the netherlands": "NL", "spain": "ES", "portugal": "PT",
    "poland": "PL", "sweden": "SE", "denmark": "DK", "norway": "NO", "finland": "FI",
    "switzerland": "CH", "austria": "AT", "belgium": "BE", "italy": "IT", "czechia": "CZ",
    "czech republic": "CZ", "romania": "RO", "serbia": "RS", "estonia": "EE", "israel": "IL",
    "turkey": "TR", "united arab emirates": "AE", "saudi arabia": "SA", "egypt": "EG",
    "south africa": "ZA", "kenya": "KE", "nigeria": "NG", "singapore": "SG", "australia": "AU",
    "new zealand": "NZ", "japan": "JP", "south korea": "KR", "korea": "KR", "china": "CN",
    "hong kong": "HK", "taiwan": "TW", "indonesia": "ID", "philippines": "PH",
    "malaysia": "MY", "vietnam": "VN", "thailand": "TH", "brazil": "BR", "mexico": "MX",
    "argentina": "AR", "colombia": "CO", "chile": "CL", "peru": "PE", "costa rica": "CR",
}

_CITIES = {
    # US
    "san francisco": "US", "bay area": "US", "new york": "US", "nyc": "US", "seattle": "US",
    "austin": "US", "boston": "US", "chicago": "US", "los angeles": "US", "denver": "US",
    "atlanta": "US", "washington, d.c.": "US", "washington dc": "US", "mountain view": "US",
    "palo alto": "US", "menlo park": "US", "sunnyvale": "US", "san jose": "US",
    "san mateo": "US", "redwood city": "US", "bellevue": "US", "miami": "US", "dallas": "US",
    "houston": "US", "philadelphia": "US", "pittsburgh": "US", "salt lake city": "US",
    "raleigh": "US", "phoenix": "US", "san diego": "US", "minneapolis": "US",
    "nashville": "US", "new mexico": "US",
    # elsewhere
    "london": "GB", "manchester": "GB", "edinburgh": "GB", "dublin": "IE",
    "toronto": "CA", "vancouver": "CA", "montreal": "CA", "ottawa": "CA",
    "berlin": "DE", "munich": "DE", "hamburg": "DE", "amsterdam": "NL", "paris": "FR",
    "sydney": "AU", "melbourne": "AU", "new south wales": "AU", "tokyo": "JP", "seoul": "KR",
    "tel aviv": "IL", "sao paulo": "BR", "são paulo": "BR", "mexico city": "MX",
    "warsaw": "PL", "krakow": "PL", "madrid": "ES", "barcelona": "ES", "lisbon": "PT",
    "stockholm": "SE", "zurich": "CH", "copenhagen": "DK", "dubai": "AE", "jakarta": "ID",
    "manila": "PH", "bogota": "CO", "bogotá": "CO", "buenos aires": "AR",
}

_LOOKUP = {**COUNTRY_NAMES, **_CITIES, **_INDIA}
_NAME_RE = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(_LOOKUP, key=len, reverse=True)) + r")(?!\w)",
    re.I,
)
# Upper-case codes only, so "Remote in US" doesn't read "in" as India.
_CODES = {"IN": "IN", "US": "US", "USA": "US", "UK": "GB", "UAE": "AE"}
_CODE_RE = re.compile(r"(?<!\w)(IN|USA|US|UK|UAE)(?!\w)")
_ISO2_RE = re.compile(r"^[A-Za-z]{2}$")


def infer_country(text: str | None) -> str | None:
    """Country from free text. India wins if mentioned; otherwise the first mention."""
    if not text:
        return None
    hits = [(m.start(), _LOOKUP[m.group(1).lower()]) for m in _NAME_RE.finditer(text)]
    hits += [(m.start(), _CODES[m.group(1)]) for m in _CODE_RE.finditer(text)]
    if not hits:
        return None
    if any(code == "IN" for _, code in hits):
        return "IN"
    return min(hits)[1]


def normalize_country_value(value: object) -> str | None:
    """ATS country field ("IN", "India", "United States") -> ISO2."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if _ISO2_RE.match(text):
        code = text.upper()
        return "GB" if code == "UK" else code
    return COUNTRY_NAMES.get(text.lower()) or infer_country(text)


def resolve_country(
    location: str | None,
    structured: object = None,
    fallback_texts: Iterable[str | None] = (),
) -> str | None:
    """India in the location text > ATS structured country > location text > fallbacks."""
    from_location = infer_country(location)
    if from_location == "IN":
        return "IN"
    code = normalize_country_value(structured)
    if code:
        return code
    if from_location:
        return from_location
    for text in fallback_texts:
        code = infer_country(text)
        if code:
            return code
    return None
