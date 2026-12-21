"""#326 decision 7: the analyze-time link step bridges existing ``name:``
collector records to this participant's history by the same most-played rule
the own-history capture rung uses, writing frozen pool aliases."""

from __future__ import annotations

from datetime import UTC, datetime

from music_intel_mcp.collector_link import link_collector_records
from music_intel_mcp.live_identity import normalize_track_name
from music_intel_mcp.models import ListenEvent, PlayContext, TrackRef
from music_intel_mcp.store import UserStore, load_aliases


def _play(spotify_id: str, name: str, artist: str, *, valid: bool = True) -> ListenEvent:
    return ListenEvent(
        track=TrackRef(spotify_id=spotify_id, name=name, artist=artist),
        played_at=datetime(2026, 1, 1, tzinfo=UTC),
        source="test",
        context=PlayContext(ms_played=180_000 if valid else 1_000),
    )


def _name_id(title: str, artist: str) -> str:
    return f"name:{normalize_track_name(title, artist)}"


def _store(tmp_path) -> UserStore:
    return UserStore(root=tmp_path / "root", pool_root=tmp_path / "pool")


def test_name_record_is_aliased_in_the_pool_to_its_history_key(tmp_path):
    store = _store(tmp_path)
    record = _name_id("Song", "Band")

    report = link_collector_records(store, [_play("s1", "Song", "Band")], [record])

    assert load_aliases(store.pool_aliases_path) == {record: "spotify:s1"}
    assert load_aliases(store.aliases_path) == {}
    assert store.resolve_track_key(record) == "spotify:s1"
    assert (report.linked, report.ambiguous_resolved, report.unmatched) == (1, 0, 0)


def test_alias_line_carries_the_link_tier(tmp_path):
    store = _store(tmp_path)
    record = _name_id("Song", "Band")

    link_collector_records(store, [_play("s1", "Song", "Band")], [record])

    line = store.pool_aliases_path.read_text(encoding="utf-8")
    assert '"tier": "collector_link"' in line


def test_ambiguous_name_links_to_the_most_played_history_track(tmp_path):
    store = _store(tmp_path)
    record = _name_id("Song", "Band")
    events = [
        _play("single", "Song", "Band"),
        _play("album", "Song", "Band"),
        _play("album", "Song", "Band"),
        _play("single", "Song", "Band", valid=False),
        _play("single", "Song", "Band", valid=False),
    ]

    report = link_collector_records(store, events, [record])

    assert store.resolve_track_key(record) == "spotify:album"
    assert (report.linked, report.ambiguous_resolved) == (1, 1)


def test_name_record_with_no_history_match_is_counted_unmatched_and_not_aliased(tmp_path):
    store = _store(tmp_path)
    record = _name_id("Unknown", "Nobody")

    report = link_collector_records(store, [_play("s1", "Song", "Band")], [record])

    assert load_aliases(store.pool_aliases_path) == {}
    assert (report.linked, report.unmatched) == (0, 1)


def test_already_aliased_record_is_frozen(tmp_path):
    store = _store(tmp_path)
    record = _name_id("Song", "Band")
    store.append_analysis_alias(record, "spotify:earlier", tier="collector_history")

    report = link_collector_records(store, [_play("s1", "Song", "Band")], [record])

    assert store.resolve_track_key(record) == "spotify:earlier"
    assert (report.linked, report.already_linked) == (0, 1)


def test_record_aliased_elsewhere_is_counted_linked_not_unmatched(tmp_path):
    # A capture alias (e.g. to an mbid) already joined this record; history has
    # no row under its name, so the report must not call it unmatched.
    store = _store(tmp_path)
    record = _name_id("Song", "Band")
    store.append_analysis_alias(record, "mbid:m1", tier="collector_history")

    report = link_collector_records(store, [_play("s1", "Other", "Band")], [record])

    assert (report.unmatched, report.already_linked) == (0, 1)


def test_only_name_records_are_considered_and_each_once(tmp_path):
    store = _store(tmp_path)
    record = _name_id("Song", "Band")
    events = [_play("s1", "Song", "Band")]

    report = link_collector_records(store, events, ["spotify:s1", "mbid:m1", record, record])

    assert load_aliases(store.pool_aliases_path) == {record: "spotify:s1"}
    assert (report.linked, report.unmatched, report.already_linked) == (1, 0, 0)
