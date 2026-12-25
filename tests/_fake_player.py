"""A music player on a fake clock, for the live-capture tests (#368).

Each part of its timeline is ``(title, seconds, level)``. The level is the
part's sound, one constant per track, so a recording that took in a neighbour
shows the neighbour's level. ``title=None`` is a pause, ``level=None`` a hole
in the stream: the read returns without those samples. The clock moves when
sound is read and when the collector sleeps.
"""

from __future__ import annotations

import numpy as np

from music_intel_mcp.capture import AudioFrame
from music_intel_mcp.nowplaying import NowPlayingInfo

RATE = 100


class FakePlayer:
    def __init__(self, *parts, title_lag_s: float = 0.0, app_id: str = "Spotify.exe") -> None:
        self.clock = 0.0
        self.captures: list[_Capture] = []
        self._title_lag_s = title_lag_s
        self._app_id = app_id
        self._titles = [title for title, _, _ in parts]
        self._levels = np.array([np.nan if level is None else level for _, _, level in parts])
        self._ends = np.cumsum([seconds for _, seconds, _ in parts])

    @property
    def over(self) -> bool:
        return self.clock >= self._ends[-1]

    def _part(self, at):
        return np.minimum(np.searchsorted(self._ends, at, side="right"), len(self._ends) - 1)

    def current(self) -> NowPlayingInfo | None:
        title = self._titles[self._part(max(0.0, self.clock - self._title_lag_s))]
        if title is None or self.over:
            return None
        return NowPlayingInfo(title=title, artist="Artist", app_id=self._app_id, process_id=1)

    def sleep(self, seconds: float) -> None:
        self.clock += seconds

    def open_capture(self, _info=None) -> _Capture:
        self.captures.append(_Capture(self))
        return self.captures[-1]


class _Capture:
    def __init__(self, player: FakePlayer) -> None:
        self._player = player
        self.stopped = False

    def start(self) -> None:
        pass

    def read(self, duration_s: float) -> AudioFrame:
        player = self._player
        at = player.clock + np.arange(int(duration_s * RATE)) / RATE
        player.clock += duration_s
        levels = np.where(at < player._ends[-1], player._levels[player._part(at)], 0.0)
        sound = levels[~np.isnan(levels)].astype(np.float32)
        return AudioFrame(samples=sound.reshape(-1, 1), sample_rate=RATE)

    def stop(self) -> None:
        self.stopped = True
