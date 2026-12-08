"""Board registry: parse config/companies.txt and build sources."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.ingest.sources.ashby import AshbySource
from app.ingest.sources.base import JobSource
from app.ingest.sources.greenhouse import GreenhouseSource
from app.ingest.sources.http import BoardNotFound, FetchError, HttpFetcher, make_client
from app.ingest.sources.lever import LeverSource
from app.ingest.sources.smartrecruiters import SmartRecruitersSource
from app.ingest.sources.workable import WorkableSource

__all__ = [
    "SOURCE_TYPES", "BoardSpec", "BoardNotFound", "FetchError", "HttpFetcher", "JobSource",
    "DEFAULT_BOARDS_FILE", "build_source", "load_boards", "make_client", "parse_board_line",
    "remove_boards",
]

SOURCE_TYPES = {
    "greenhouse": GreenhouseSource,
    "lever": LeverSource,
    "ashby": AshbySource,
    "workable": WorkableSource,
    "smartrecruiters": SmartRecruitersSource,
}
DEFAULT_BOARDS_FILE = Path(__file__).resolve().parents[3] / "config" / "companies.txt"
_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class BoardSpec:
    kind: str
    token: str

    @property
    def name(self) -> str:
        return f"{self.kind}:{self.token}"


def parse_board_line(line: str) -> BoardSpec | None:
    """'greenhouse:stripe' -> BoardSpec. Blank lines and '#' comments -> None."""
    text = line.split("#", 1)[0].strip()
    if not text:
        return None
    kind, sep, token = text.partition(":")
    kind, token = kind.strip().lower(), token.strip()
    if not sep or kind not in SOURCE_TYPES or not _TOKEN_RE.match(token):
        raise ValueError(f"bad board line {line.strip()!r}; expected <{'|'.join(SOURCE_TYPES)}>:<token>")
    return BoardSpec(kind, token)


def load_boards(path: Path = DEFAULT_BOARDS_FILE) -> list[BoardSpec]:
    specs: list[BoardSpec] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            spec = parse_board_line(line)
        except ValueError as exc:
            raise ValueError(f"{path.name}:{lineno}: {exc}") from None
        if spec and spec.name not in seen:
            seen.add(spec.name)
            specs.append(spec)
    return specs


def build_source(spec: BoardSpec, fetcher: HttpFetcher) -> JobSource:
    return SOURCE_TYPES[spec.kind](spec.token, fetcher)


def remove_boards(path: Path, names: set[str]) -> int:
    """Delete the given boards' lines from the file, keeping comments. Returns lines removed."""
    kept, removed = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            spec = parse_board_line(line)
        except ValueError:
            spec = None
        if spec and spec.name in names:
            removed += 1
        else:
            kept.append(line)
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return removed
