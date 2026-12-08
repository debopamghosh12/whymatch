"""Normalised job postings: HTML -> quotable plain text, remote detection, hashing."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser


@dataclass(frozen=True)
class JobPosting:
    source: str  # ATS: "greenhouse" | "lever" | "ashby" | "workable" | "smartrecruiters"
    source_job_id: str
    company: str
    title: str
    location: str | None
    is_remote: bool
    description: str  # plain text, one JD line per line
    url: str | None
    posted_at: datetime | None
    country: str | None = None  # ISO 3166-1 alpha-2, see app/ingest/geo.py
    department: str | None = None  # ATS department/team, "Engineering / Platform"

    @property
    def content_hash(self) -> str:
        return content_hash(self.company, self.title, self.description)


# --- HTML -> text -------------------------------------------------------------

# Tags that start a new paragraph (blank line before/after) vs. just a new line.
_PARAGRAPH_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "table", "blockquote", "pre", "hr"}
_LINE_TAGS = {"div", "section", "article", "header", "footer", "li", "tr", "dt", "dd", "dl", "br"}
_SKIP_TAGS = {"script", "style", "head", "title", "noscript"}
_BULLET_RE = re.compile(r"^[•●▪◦·∙‣⁃]\s*")
_EMPTY_MARKER_RE = re.compile(r"^(-|\d+\.)$")


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._cur: list[str] = []
        self._lists: list[list] = []  # stack of [tag, counter]
        self._li_depth = 0
        self._skip = 0

    def _only_marker(self) -> bool:
        text = _collapse("".join(self._cur))
        return not text or bool(_EMPTY_MARKER_RE.match(text))

    def _break(self) -> None:
        text = _collapse("".join(self._cur))
        self._cur = []
        if text.startswith("- "):  # <li> that also contains a literal bullet glyph
            text = "- " + _BULLET_RE.sub("", text[2:], count=1)
        else:  # "• foo" written as plain text -> "- foo"
            text = _BULLET_RE.sub("- ", text, count=1)
        if text and not _EMPTY_MARKER_RE.match(text):
            self.lines.append(text)

    def _paragraph(self) -> None:
        if self._li_depth:
            # Inside a list item (e.g. Ashby's <li><p>..</p></li>): keep the bullet
            # attached to its text and don't put blank lines between items.
            if not self._only_marker():
                self._break()
            return
        self._break()
        if self.lines and self.lines[-1] != "":
            self.lines.append("")

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _SKIP_TAGS:
            self._skip += 1
        elif self._skip:
            return
        elif tag == "li":
            self._break()
            self._li_depth += 1
            if self._lists and self._lists[-1][0] == "ol":
                self._lists[-1][1] += 1
                self._cur.append(f"{self._lists[-1][1]}. ")
            else:
                self._cur.append("- ")
        elif tag in ("ul", "ol"):
            self._paragraph()
            self._lists.append([tag, 0])
        elif tag in _PARAGRAPH_TAGS:
            self._paragraph()
        elif tag in _LINE_TAGS:
            self._break()

    def handle_startendtag(self, tag: str, attrs) -> None:
        if tag in ("br", "hr"):
            self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
        elif self._skip:
            return
        elif tag in ("ul", "ol"):
            if self._lists:
                self._lists.pop()
            if not self._lists:
                self._li_depth = 0  # tolerate unclosed <li>
            self._paragraph()
        elif tag == "li":
            self._break()
            self._li_depth = max(0, self._li_depth - 1)
        elif tag in _PARAGRAPH_TAGS:
            self._paragraph()
        elif tag in _LINE_TAGS:
            self._break()

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._cur.append(data)

    def text(self) -> str:
        self._break()
        lines = self.lines
        while lines and lines[-1] == "":
            lines.pop()
        while lines and lines[0] == "":
            lines.pop(0)
        return "\n".join(lines)


def html_to_text(raw: str | None, *, escaped: bool = False) -> str:
    """Convert JD HTML to plain text, one block/bullet per line.

    `escaped=True` for Greenhouse, whose `content` is HTML-escaped HTML
    (`&lt;p&gt;...`); it is unescaped once before parsing.
    """
    if not raw:
        return ""
    if escaped:
        raw = html.unescape(raw)
    parser = _TextExtractor()
    parser.feed(raw)
    parser.close()
    return parser.text()


# --- remote detection --------------------------------------------------------

_REMOTE_FIELD_RE = re.compile(
    r"\b(remote|work from home|wfh|work from anywhere|anywhere in the world|distributed)\b", re.I
)
# Description evidence must be about *this role*. Company boilerplate such as
# "we have a hybrid working policy ... work from home" or "a flexible model ...
# fully remote teams" must not count.
_REMOTE_DESC_RE = re.compile(
    r"\b(?:this|the) (?:role|position|job|opportunity) (?:is|will be|can be) "
    r"(?:an? )?(?:fully |100% |completely )?remote\b"
    r"|\b(?:fully|100%) remote (?:role|position|job|opportunity)\b"
    r"|\bis an? (?:fully |100% )?remote (?:role|position|job|opportunity)\b"
    r"|\bremote (?:within|from anywhere in) [A-Z][a-z]+",
    re.I,
)
_NOT_REMOTE_RE = re.compile(
    r"\b(not (?:a |fully )?remote|no remote|non[- ]remote|not open to remote|"
    r"remote work is not|on[- ]?site only|in[- ]office only|office[- ]based only)",
    re.I,
)
_HYBRID_RE = re.compile(r"\bhybrid\b", re.I)


def _says_remote(text: str | None, pattern: re.Pattern) -> bool:
    return bool(text) and bool(pattern.search(text)) and not _NOT_REMOTE_RE.search(text)


def _description_says_remote(description: str | None) -> bool:
    """Judge line by line so a negation/hybrid mention only cancels its own line."""
    for line in (description or "").splitlines():
        if _REMOTE_DESC_RE.search(line) and not _NOT_REMOTE_RE.search(line) and not _HYBRID_RE.search(line):
            return True
    return False


def detect_remote(
    location: str | None, title: str | None, description: str | None, hint: bool | None = None
) -> bool:
    """Remote if the ATS says so, or location/title mention it, or the JD clearly does.

    `hint` is the ATS's own flag when it has one (Lever workplaceType, Ashby isRemote).
    A False hint still lets an explicit "Remote" location/title win, but skips the
    looser description check.
    """
    if hint is True:
        return True
    if _says_remote(location, _REMOTE_FIELD_RE) or _says_remote(title, _REMOTE_FIELD_RE):
        return True
    if hint is False:
        return False
    return _description_says_remote(description)


# --- role type ---------------------------------------------------------------

_ENG_TITLE_RE = re.compile(
    r"\b(engineer(?:ing)?|developer|programmer|sde|swe|devops|sre|architect|"
    r"data scientist|machine learning|ml|full[- ]?stack|back[- ]?end|front[- ]?end|"
    r"test automation|qa automation|security researcher)\b",
    re.I,
)
_NOT_ENG_TITLE_RE = re.compile(
    r"\b(sales|solutions?|customer|support|field|pre-?sales|value|partner)\s+engineer"
    r"|\b(recruit\w*|talent|account executive|marketing)\b",
    re.I,
)


def is_engineering_role(title: str | None) -> bool:
    """Software/data engineering roles; excludes sales/solutions/support 'engineers'."""
    return bool(title) and bool(_ENG_TITLE_RE.search(title)) and not _NOT_ENG_TITLE_RE.search(title)


# --- hashing / misc ----------------------------------------------------------


def _norm_for_hash(text: str | None) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")).strip().casefold()


def content_hash(company: str, title: str, description: str) -> str:
    """sha256 of normalised company|title|description (case/whitespace-insensitive)."""
    key = "|".join(_norm_for_hash(x) for x in (company, title, description))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def parse_datetime(value: str | int | float | None) -> datetime | None:
    """ISO-8601 string or epoch milliseconds -> aware UTC datetime."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1000, UTC)
    dt = datetime.fromisoformat(value)
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).astimezone(UTC)


def company_from_slug(slug: str) -> str:
    return slug.replace("-", " ").replace("_", " ").title()


def join_departments(*parts: object) -> str | None:
    """Unique non-empty department/team names joined with " / "."""
    names = [clean_str(str(p)) for p in parts if p]
    return " / ".join(dict.fromkeys(n for n in names if n)) or None


def clean_str(value: object) -> str | None:
    text = _collapse(str(value)) if value is not None else ""
    return text or None
