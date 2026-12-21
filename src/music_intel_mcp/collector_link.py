"""Analyze-time link step for passive-collector records (#326 decision 7).

Before #326 the tray collector ran with no credentials, so every record it
wrote is keyed ``name:<title>\\x1f<artist>`` and never met history, whose keys
are ``spotify:``/``isrc:``/``mbid:``. This step bridges those records to the
participant's own history with the rule the own-history capture rung uses
(:class:`~music_intel_mcp.live_identity.SpotifyHistoryIndex`: the
most-played history track of that name wins) and records the join as a pool
alias, so the record keeps its key and the analysis stays where it was.

The alias is frozen (:meth:`~music_intel_mcp.store.UserStore.append_analysis_alias`):
a record already aliased -- at capture time or by an earlier run -- is
counted, never re-aliased. Runs on every ``analyze``; with nothing left to
link it writes nothing.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .live_identity import SpotifyHistoryIndex
from .models import ListenEvent
from .store import UserStore

COLLECTOR_LINK_TIER = "collector_link"
_NAME_PREFIX = "name:"


@dataclass(frozen=True)
class LinkReport:
    """Counts over the distinct ``name:`` records seen. ``ambiguous_resolved``
    is the subset of ``linked`` whose name matched more than one history
    track and went to the most-played one."""

    linked: int = 0
    ambiguous_resolved: int = 0
    unmatched: int = 0
    already_linked: int = 0


def link_collector_records(
    store: UserStore, events: Iterable[ListenEvent], track_ids: Iterable[str]
) -> LinkReport:
    """Alias each distinct ``name:`` id in ``track_ids`` to its history key."""
    index = SpotifyHistoryIndex.from_events(events)
    linked = ambiguous = unmatched = already = 0
    for track_id in sorted({t for t in track_ids if t.startswith(_NAME_PREFIX)}):
        if store.resolve_track_key(track_id) != track_id:
            already += 1
            continue
        match = index.lookup_key(track_id[len(_NAME_PREFIX) :])
        if match is None:
            unmatched += 1
            continue
        if store.append_analysis_alias(track_id, match.track_key, tier=COLLECTOR_LINK_TIER):
            linked += 1
            if match.candidates > 1:
                ambiguous += 1
        else:
            already += 1
    return LinkReport(
        linked=linked, ambiguous_resolved=ambiguous, unmatched=unmatched, already_linked=already
    )
