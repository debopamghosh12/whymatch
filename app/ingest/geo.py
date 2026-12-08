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
    "greece": "GR", "croatia": "HR", "luxembourg": "LU", "hungary": "HU", "bulgaria": "BG",
    "ukraine": "UA", "lithuania": "LT", "latvia": "LV", "slovakia": "SK", "slovenia": "SI",
    "cyprus": "CY", "malta": "MT", "iceland": "IS", "uruguay": "UY", "pakistan": "PK",
    "bangladesh": "BD", "sri lanka": "LK", "nepal": "NP", "qatar": "QA", "morocco": "MA",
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
    "nashville": "US", "new mexico": "US", "washington d.c.": "US", "washington, dc": "US",
    # US states ("Remote - California"); Georgia is left out (also a country)
    "alabama": "US", "alaska": "US", "arizona": "US", "arkansas": "US", "california": "US",
    "colorado": "US", "connecticut": "US", "delaware": "US", "florida": "US", "hawaii": "US",
    "idaho": "US", "illinois": "US", "indiana": "US", "iowa": "US", "kansas": "US",
    "kentucky": "US", "louisiana": "US", "maine": "US", "maryland": "US", "massachusetts": "US",
    "michigan": "US", "minnesota": "US", "mississippi": "US", "missouri": "US", "montana": "US",
    "nebraska": "US", "nevada": "US", "new hampshire": "US", "new jersey": "US",
    "new york state": "US", "north carolina": "US", "north dakota": "US", "ohio": "US",
    "oklahoma": "US", "oregon": "US", "pennsylvania": "US", "rhode island": "US",
    "south carolina": "US", "south dakota": "US", "tennessee": "US", "texas": "US", "utah": "US",
    "vermont": "US", "virginia": "US", "washington": "US", "west virginia": "US",
    "wisconsin": "US", "wyoming": "US",
    # elsewhere
    "london": "GB", "manchester": "GB", "edinburgh": "GB", "dublin": "IE",
    "toronto": "CA", "vancouver": "CA", "montreal": "CA", "ottawa": "CA",
    "berlin": "DE", "munich": "DE", "hamburg": "DE", "amsterdam": "NL", "paris": "FR",
    "sydney": "AU", "melbourne": "AU", "new south wales": "AU", "tokyo": "JP", "seoul": "KR",
    "tel aviv": "IL", "sao paulo": "BR", "são paulo": "BR", "mexico city": "MX",
    "warsaw": "PL", "krakow": "PL", "madrid": "ES", "barcelona": "ES", "lisbon": "PT",
    "stockholm": "SE", "zurich": "CH", "copenhagen": "DK", "dubai": "AE", "jakarta": "ID",
    "manila": "PH", "bogota": "CO", "bogotá": "CO", "buenos aires": "AR",
    "zagreb": "HR", "athens": "GR", "budapest": "HU", "sofia": "BG", "kyiv": "UA",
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
# "Remote - AZ", "Remote, TX": a US state code right after "Remote". IN (Indiana) is
# left out on purpose: "Remote - IN" means India far more often.
_US_STATE_CODES = (
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
    "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
).split()
_REMOTE_STATE_RE = re.compile(r"\bRemote\s*[-\u2013,]\s*(" + "|".join(_US_STATE_CODES) + r")(?![\w.])")


def infer_country(text: str | None) -> str | None:
    """Country from free text. India wins if mentioned; otherwise the first mention."""
    if not text:
        return None
    hits = [(m.start(), _LOOKUP[m.group(1).lower()]) for m in _NAME_RE.finditer(text)]
    hits += [(m.start(), _CODES[m.group(1)]) for m in _CODE_RE.finditer(text)]
    hits += [(m.start(), "US") for m in _REMOTE_STATE_RE.finditer(text)]
    if not hits:
        return None
    if any(code == "IN" for _, code in hits):
        return "IN"
    return min(hits)[1]


def lookup_place(name: str) -> str | None:
    """Country of an exact place name ("Bengaluru", "new delhi", "USA"), else None."""
    name = name.strip()
    return _LOOKUP.get(name.lower()) or _CODES.get(name)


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


# --- remote regions -------------------------------------------------------------

REGIONS = ("global", "apac", "emea", "europe", "americas")
_REGION_RE = {
    "global": re.compile(r"(?<!\w)(global|globally|worldwide|world ?wide|anywhere|any location)(?!\w)", re.I),
    "apac": re.compile(r"(?<!\w)(apac|apj|asia[- ]pacific|asia|south asia)(?!\w)", re.I),
    "emea": re.compile(r"(?<!\w)(emea|mena|middle east|africa)(?!\w)", re.I),
    "europe": re.compile(r"(?<!\w)(europe|european union|eu|cet|uk ?& ?ireland|dach|nordics|benelux)(?!\w)", re.I),
    "americas": re.compile(r"(?<!\w)(americas|amer|north america|latam|latin america|south america|noram)(?!\w)", re.I),
}
REGION_COUNTRIES = {
    "apac": {"IN", "SG", "AU", "NZ", "JP", "KR", "CN", "HK", "TW", "ID", "PH", "MY", "VN", "TH",
             "BD", "LK", "PK", "NP"},
    "emea": {"GB", "IE", "DE", "FR", "NL", "ES", "PT", "PL", "SE", "DK", "NO", "FI", "CH", "AT",
             "BE", "IT", "CZ", "RO", "RS", "EE", "IL", "TR", "AE", "SA", "EG", "ZA", "KE", "NG"},
    "europe": {"GB", "IE", "DE", "FR", "NL", "ES", "PT", "PL", "SE", "DK", "NO", "FI", "CH", "AT",
               "BE", "IT", "CZ", "RO", "RS", "EE"},
    "americas": {"US", "CA", "BR", "MX", "AR", "CO", "CL", "PE", "CR"},
}


def infer_regions(text: str | None) -> list[str]:
    """Region scopes named in a location ("Remote, APAC" -> ["apac"]), in REGIONS order."""
    if not text:
        return []
    return [r for r in REGIONS if _REGION_RE[r].search(text)]


def regions_covering(countries: Iterable[str]) -> list[str]:
    """Regions a remote job may name and still be open to someone in `countries`."""
    wanted = {c.upper() for c in countries}
    return ["global"] + [r for r, members in REGION_COUNTRIES.items() if members & wanted]
