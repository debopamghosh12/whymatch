from datetime import UTC, datetime, timedelta

from app.ingest.listings import (
    MULTI_LOCATION_WINDOW,
    REPOST_GAP,
    Link,
    ListingRow,
    link_listings,
)

T0 = datetime(2026, 11, 1, tzinfo=UTC)
NOW = 100  # "today", in days after T0


def row(id_, days=0, active=True, h="h", first_seen=None, last_seen=None):
    """posted = T0+days. By default first seen when posted and still seen today."""
    d = lambda n: T0 + timedelta(days=n)  # noqa: E731
    return ListingRow(
        id=id_, content_hash=h, is_active=active, posted=d(days),
        first_seen=d(days if first_seen is None else first_seen),
        last_seen=d(NOW if last_seen is None else last_seen),
    )


def test_unique_hashes_are_unlinked():
    assert link_listings([row(1, h="a"), row(2, h="b")]) == {1: Link(), 2: Link()}


def test_multi_location_within_window_is_grouped_not_repost():
    links = link_listings([row(1), row(2, days=3), row(3, days=MULTI_LOCATION_WINDOW.days)])
    assert links == {1: Link(1, None), 2: Link(1, None), 3: Link(1, None)}


def test_group_id_is_oldest_regardless_of_id_order():
    links = link_listings([row(9, days=0), row(4, days=2)])
    assert links[4].group_id == links[9].group_id == 9


def test_gap_between_windows_is_neither():
    links = link_listings([row(1), row(2, days=20)])
    assert links == {1: Link(), 2: Link()}


def test_active_pair_30_plus_days_apart_is_repost():
    links = link_listings([row(1), row(2, days=REPOST_GAP.days)])
    assert links == {1: Link(), 2: Link(None, 1)}
    assert link_listings([row(1), row(2, days=REPOST_GAP.days - 1)])[2] == Link()


def test_taken_down_then_relisted_is_repost_even_if_close():
    # Original last seen on day 5, new id first appears day 7 (posted day 7).
    links = link_listings([row(1, active=False, last_seen=5), row(2, days=7)])
    assert links == {1: Link(), 2: Link(None, 1)}


def test_sibling_city_closing_is_not_a_repost():
    # Bengaluru + Hyderabad listed together; Bengaluru later filled/closed.
    links = link_listings([row(1, active=False, last_seen=50), row(2, days=2)])
    assert links == {1: Link(), 2: Link()}


def test_relisted_in_two_cities_points_at_original_and_is_grouped():
    links = link_listings([
        row(1, active=False, last_seen=20),
        row(2, days=40),
        row(3, days=42),
    ])
    assert links[1] == Link()
    assert links[2] == Link(group_id=2, duplicate_of=1)
    assert links[3] == Link(group_id=2, duplicate_of=1)


def test_inactive_rows_are_never_grouped():
    links = link_listings([row(1, active=False), row(2, active=False)])
    assert links[1].group_id is None and links[2].group_id is None


def test_hashes_are_independent():
    links = link_listings([row(1, h="a"), row(2, days=1, h="a"), row(3, h="b"), row(4, days=60, h="b")])
    assert links[2] == Link(1, None)
    assert links[4] == Link(None, 3)


def test_ties_broken_by_id():
    links = link_listings([row(5, days=0), row(3, days=0)])
    assert links[3] == links[5] == Link(group_id=3)
