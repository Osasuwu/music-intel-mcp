"""The part of a capture that is certainly one track's own sound (#368).

A loopback capture records whatever the app plays, while the track's name is
read from the media session. The two only belong together while the name is
read again and again: a listener skips, a track ends, playback pauses, another
app takes over. :func:`track_sound`, which the owner's collector and the
friends' one share, therefore reads the sound in short pieces
and asks after each one whether the track still plays. A piece is handed out
only once the track was still playing :data:`TAIL_S` later, because a new title
can be seen after its sound has begun.

What it cannot see: a jump inside the track (all of it is still that track),
and a sound that another tab of the same browser makes without a media
session of its own (one browser is one process tree to Windows).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator

from .capture import AudioFrame, LoopbackSource

READ_S = 1.0
TAIL_S = 3.0
MAX_SOUNDLESS_READS = 20
"""20 s of zeros, or up to 40 s when the backend waits for samples that do not
come. A start of 11 s was observed live (#275)."""


class TrackLost(Exception):
    """The track is no longer what the app plays. The message says why."""

    def __init__(self, why: str, heard_s: float) -> None:
        super().__init__(f"{why}, {heard_s:.0f} s of sound")
        self.heard_s = heard_s


class NoSound(TrackLost):
    """The app says it plays the track and gives no sound: the track plays on
    another device, or the capture has died."""


def track_sound(
    capture: LoopbackSource,
    lost: Callable[[], str | None],
    *,
    read_s: float = READ_S,
    tail_s: float = TAIL_S,
    max_soundless_reads: int | None = MAX_SOUNDLESS_READS,
) -> Iterator[AudioFrame | None]:
    """Start ``capture`` and yield the track's sound, piece by piece, until
    :class:`TrackLost`. ``lost`` answers why the track is over, or ``None``
    while it plays.

    ``None`` in the stream is a break: sound is missing there, so what follows
    does not continue what came before. Silence is not a break: it comes as
    pieces of zeros, and the caller decides what it means.
    ``max_soundless_reads`` in a row, of either kind, end it with
    :class:`NoSound`; ``None`` waits for as long as the track plays.

    Close the generator to stop the capture before the track is over."""
    unsure: deque[AudioFrame] = deque()
    unsure_samples = 0
    heard_s = 0.0
    soundless = 0
    capture.start()
    try:
        while True:
            frame = capture.read(read_s)
            reason = lost()
            if reason is not None:
                raise TrackLost(reason, heard_s)
            # The backend returns short when more than a second is missing; a
            # smaller hole goes unseen (#344).
            missing = len(frame.samples) < int(read_s * frame.sample_rate)
            # Windows hands out zeros for an app that renders nothing.
            if missing or not frame.samples.any():
                soundless += 1
                if soundless == max_soundless_reads:
                    raise NoSound("the app plays and gives no sound", heard_s)
            else:
                soundless = 0
                heard_s += len(frame.samples) / frame.sample_rate
            if missing:
                unsure.clear()
                unsure_samples = 0
                yield None
                continue
            unsure.append(frame)
            unsure_samples += len(frame.samples)
            while unsure_samples - len(unsure[0].samples) >= tail_s * frame.sample_rate:
                sure = unsure.popleft()
                unsure_samples -= len(sure.samples)
                yield sure
    finally:
        capture.stop()
