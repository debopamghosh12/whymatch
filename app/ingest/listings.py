"""Relations between listings that share a content_hash.

- Multi-location listing: both active, posted within MULTI_LOCATION_WINDOW of each
  other -> same group_id (one card, e.g. "Bengaluru, Hyderabad"). No ghost penalty.
- Repost: an older listing with the same content was deactivated *and the newer one
  only appeared after it was gone* (first_seen > older.last_seen), or the older one was
  posted at least REPOST_GAP earlier -> duplicate_of = the oldest such listing.
  Ghost penalty. (Requiring "appeared after it was gone" keeps a multi-location
  sibling from becoming a "repost" when the other city's listing closes.)

Active pairs posted between the two windows apart are neither.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

MULTI_LOCATION_WINDOW = timedelta(days=14)
REPOST_GAP = timedelta(days=30)


@dataclass(frozen=True)
class ListingRow:
    id: int
    content_hash: str
    is_active: bool
    posted: datetime  # posted_at, or first_seen_at when the ATS gives no date
    first_seen: datetime
    last_seen: datetime


@dataclass(frozen=True)
class Link:
    group_id: int | None = None
    duplicate_of: int | None = None


def link_listings(rows: Iterable[ListingRow]) -> dict[int, Link]:
    by_hash: dict[str, list[ListingRow]] = defaultdict(list)
    for row in rows:
        by_hash[row.content_hash].append(row)

    links: dict[int, Link] = {}
    for same in by_hash.values():
        same.sort(key=lambda r: (r.posted, r.id))  # oldest first
        duplicate_of = _reposts(same)
        group_of = _groups(same)
        for r in same:
            links[r.id] = Link(group_of.get(r.id), duplicate_of.get(r.id))
    return links


def _reposts(rows: list[ListingRow]) -> dict[int, int]:
    out: dict[int, int] = {}
    for i, newer in enumerate(rows):
        for older in rows[:i]:  # oldest first, so the first match is the original
            relisted = not older.is_active and newer.first_seen > older.last_seen
            if relisted or newer.posted - older.posted >= REPOST_GAP:
                out[newer.id] = older.id
                break
    return out


def _groups(rows: list[ListingRow]) -> dict[int, int]:
    active = [r for r in rows if r.is_active]
    parent = {r.id: r.id for r in active}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(active):
        for b in active[i + 1:]:
            if b.posted - a.posted <= MULTI_LOCATION_WINDOW:
                parent[find(b.id)] = find(a.id)

    members: dict[int, list[ListingRow]] = defaultdict(list)
    for r in active:
        members[find(r.id)].append(r)

    out: dict[int, int] = {}
    for group in members.values():
        if len(group) > 1:
            oldest = group[0].id  # `active` is sorted oldest first
            for r in group:
                out[r.id] = oldest
    return out
