"""Replay guards (#280, S4): the ``control_source`` behind run control.

:class:`ReplayGuards` is the callable :func:`~music_intel_mcp.replay_capture.process_replay_queue`
takes as ``control_source``. Run control polls it before each track, before
every capture read and on every re-poll during a pause, so both guards run at
start, at every poll and at resume. It answers ``pause`` while either guard
holds and ``continue`` otherwise; it never answers ``stop``.

* **Audibility check** (:class:`AudibilityCheck`) — replay never plays
  audibly. The capture route is per-app output to an endpoint nobody hears
  (#275), so the check reads the *default* render endpoint. It passes when that
  endpoint is muted, or every active session of the replay browser on it is
  muted, or the replay browser has no active session on it. A session left
  inactive on the default endpoint after per-app rerouting renders nothing and
  counts as no session. A read error counts as unmuted, so it fails. Once it
  has failed, "no active session" no longer passes: the pause that followed
  silenced the browser, so only a mute (endpoint or browser session) clears
  the failure, and the run otherwise waits. Sessions are matched by exe stem,
  so the replay browser must not be one the participant listens in.
* **SMTC yield** (:class:`SmtcYield`) — replay steps aside when the
  participant listens. A non-replay SMTC session that is ``PLAYING`` *and*
  rendering audio (an active Core Audio session of that app above
  :data:`PEAK_RENDERING`, on any active render endpoint) starts a yield; replay
  resumes once no such session has been seen for :data:`QUIET_RESUME_S`. A
  ``PLAYING`` session whose app has audio sessions that are all silent is the
  Spotify Connect phantom (#275) and does not yield. A ``PLAYING`` session
  whose app has no audio session at all keeps the locked rule (it yields): the
  peak meter can only refine the rule where it has evidence. A ``PLAYING``
  session whose title and artist match a track the replay itself started
  (:class:`ReplayOwnTracks`) is the replay's own mirror and never yields,
  whatever its audio sessions show (#310: with no ``Spotify.exe`` audio
  session the phantom fell under the locked rule and the run yielded to
  itself every cycle). Titles are compared without regard to brackets and
  dashes (#359). A session showing any other track still yields.
  Owner's answers
  on #280 (2026-12-04): pycaw/comtypes for Core Audio; yield on ``PLAYING`` and
  rendering. The quiet window restarts at each rendering poll, which absorbs a
  quiet passage that reads silent for a poll (the counter raised there).
  A replay on an account of its own runs without this guard (#361): capture is
  per process, so the participant's own sound does not reach the replay's.

Journal: ``replay_guard_journal.jsonl`` under the data root gets one line for
every failing check and one for every change of a guard's result (so the
first check, each failure and each recovery are on record, and a steady pass
adds nothing). A failed audibility check also shows a local Windows
notification, once per failure episode; a run stop shows one from
:func:`process_replay_queue`. A failing SMTC read is on record too (guard
``smtc_read``): its first failure, a reminder every
:data:`READ_FAILURE_JOURNAL_EVERY_S` while it lasts, and its recovery.

**Bounded reads** (#311): every Windows read runs through a
:class:`BoundedReader`, on a worker thread with a wait of at most
:data:`GUARD_READ_TIMEOUT_S`. A read that does not return in time raises
:class:`GuardReadTimeout`, which each guard handles like any other read error
(the audibility check fails, the SMTC yield reads nobody listening). The
blocked call cannot be cancelled, so it is left to finish on its thread; until
it does, the reader is not called again and fails at once. The main thread
waits in short slices, so Ctrl+C still reaches it. Without this an SMTC call
into a frozen browser hung a live run for 8 hours.

The Windows readers at the bottom are thin Core Audio / SMTC calls, checked
against a live session; the logic above them is tested with fakes.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Generic, Protocol, TypeVar
from xml.sax.saxutils import escape

from .models import TrackRef
from .nowplaying import _app_stem
from .replay_control import ControlSignal, Notifier
from .store import UserStore

logger = logging.getLogger(__name__)

T = TypeVar("T")

QUIET_RESUME_S = 30.0
"""Grill 2026-11-03 D2a: replay resumes after 30 s with nobody listening."""

PEAK_RENDERING = 1e-3
"""A session peak above this counts as rendering audio. The phantom reads 0.0."""

GUARD_READ_TIMEOUT_S = 2.0
"""The longest a guard waits for one Windows read (#311). A healthy SMTC or
Core Audio read returns in well under a second; the guards poll before every
0.5 s capture read, so a longer wait would stall the capture itself."""

READ_FAILURE_JOURNAL_EVERY_S = 60.0
"""While SMTC reads keep failing, the journal gets a reminder line this often
(#311): a run whose reads time out says so instead of sitting silent, without
a line for every 0.5 s poll."""

_WAIT_SLICE_S = 0.1
"""The main thread waits for a read in slices this long, so Ctrl+C is not held
up by one long native wait."""

OWN_TRACKS_REMEMBERED = 2
"""How many of the replay's latest tracks count as its own mirror (#310): the
current one and the one before it, so a mirror whose ``PLAYING`` status
updates a poll before its title does not read as the participant."""

TOAST_APP_ID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
"""A registered AUMID an unpackaged process can show toasts under (PowerShell's)."""


@dataclass(frozen=True)
class AudioSessionView:
    """One Core Audio session: the owning process's exe stem, state, mute."""

    stem: str
    active: bool
    muted: bool


@dataclass(frozen=True)
class EndpointView:
    muted: bool
    sessions: tuple[AudioSessionView, ...]


@dataclass(frozen=True)
class SmtcSessionView:
    app_id: str
    playing: bool
    title: str = ""
    artist: str = ""


@dataclass(frozen=True)
class GuardResult:
    passed: bool
    reason: str


def replay_guard_journal_path(store: UserStore) -> Path:
    return store.root / "replay_guard_journal.jsonl"


class GuardReadTimeout(TimeoutError):
    """A guard read did not return within its bound, or an earlier one is still
    blocked (#311)."""


def _detached(exc: BaseException) -> BaseException:
    """``exc`` without the frames of the thread it was raised on."""
    exc.__context__ = exc.__cause__ = None
    return exc.with_traceback(None)


class _Call:
    def __init__(self, started: float) -> None:
        self.started = started
        self.done = threading.Event()
        self.value: object = None
        self.error: BaseException | None = None


class BoundedReader(Generic[T]):
    """Call ``read`` on a worker thread and wait at most ``timeout_s`` (#311).

    ``thread_scope`` is entered on the worker around the call (COM
    initialisation for the Windows readers). An error from ``read`` is caught
    inside that scope, its traceback dropped there (so no frame keeps a COM
    object of that thread alive past it), and raised again here. A call still
    blocked from an earlier poll makes the next one raise at once, without
    starting another thread; once it returns, reads go on as normal."""

    def __init__(
        self,
        read: Callable[[], T],
        *,
        name: str,
        timeout_s: float = GUARD_READ_TIMEOUT_S,
        thread_scope: Callable[[], contextlib.AbstractContextManager[object]] = (
            contextlib.nullcontext
        ),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = read
        self._name = name
        self._timeout_s = timeout_s
        self._scope = thread_scope
        self._clock = clock
        self._blocked: _Call | None = None

    def _work(self, call: _Call) -> None:
        try:
            with self._scope():
                try:
                    call.value = self._read()
                except BaseException as exc:  # noqa: BLE001 -- handed to the caller
                    call.error = _detached(exc)
        except BaseException as exc:  # noqa: BLE001 -- the scope itself failed
            if call.error is None:
                call.error = _detached(exc)
        finally:
            call.done.set()

    def __call__(self) -> T:
        now = self._clock()
        if self._blocked is not None:
            if not self._blocked.done.is_set():
                raise GuardReadTimeout(
                    f"{self._name} read still blocked after {now - self._blocked.started:.0f} s"
                )
            self._blocked = None  # it came back late; its result is stale, read afresh
        call = _Call(now)
        threading.Thread(
            target=self._work, args=(call,), name=f"guard-read-{self._name}", daemon=True
        ).start()
        deadline = now + self._timeout_s
        while not call.done.wait(max(0.0, min(_WAIT_SLICE_S, deadline - self._clock()))):
            if self._clock() >= deadline:
                self._blocked = call
                raise GuardReadTimeout(
                    f"{self._name} read did not return within {self._timeout_s:g} s"
                )
        if call.error is not None:
            raise call.error
        return call.value  # type: ignore[return-value]


class AudibilityCheck:
    def __init__(
        self, read_default_endpoint: Callable[[], EndpointView], *, browser_stem: str
    ) -> None:
        self._read = read_default_endpoint
        self._stem = browser_stem.lower()
        self._failed = False

    def run(self) -> GuardResult:
        result = self._check()
        self._failed = not result.passed
        return result

    def _check(self) -> GuardResult:
        try:
            view = self._read()
        except Exception as exc:  # noqa: BLE001 -- a read error counts as unmuted
            return GuardResult(False, f"read error counts as unmuted: {exc}")
        if view.muted:
            return GuardResult(True, "default endpoint muted")
        browser = [s for s in view.sessions if s.stem.lower() == self._stem]
        live = [s for s in browser if s.active]
        if live and all(s.muted for s in live):
            return GuardResult(True, f"{self._stem} session muted on the default endpoint")
        if not live and self._failed:
            # The pause that followed the failure silenced the browser, so
            # "no active session" proves nothing about the route; resuming on
            # it would leak audible replay every cycle (#280 review). Only a
            # mute clears a failure; otherwise the run waits.
            if browser and all(s.muted for s in browser):
                return GuardResult(True, f"{self._stem} session muted on the default endpoint")
            return GuardResult(
                False,
                f"{self._stem} was audible on the default endpoint; still paused -- fix the "
                "route (or mute) to resume",
            )
        if not live:
            return GuardResult(True, f"no active {self._stem} session on the default endpoint")
        return GuardResult(False, f"{self._stem} plays unmuted on the default endpoint")


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


_TITLE_PUNCTUATION = re.compile(r"[()\[\]{}\-\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
"""Brackets, the hyphen-minus, the Unicode hyphens and dashes, the minus sign."""


def _norm_title(title: str) -> str:
    """:func:`_norm` with brackets and dashes read as spaces (#359). A title
    made of nothing else keeps them, so it is not taken for an empty one."""
    return _norm(_TITLE_PUNCTUATION.sub(" ", title)) or _norm(title)


class ReplayOwnTracks:
    """The tracks the replay itself started, the latest
    :data:`OWN_TRACKS_REMEMBERED` of them (#310).

    An SMTC session showing one of them is the replay's own playback mirrored
    into another app (the Spotify Connect phantom of desktop Spotify on the
    replay account), not the participant listening. A session matches when its
    title equals the track's name and one artist string contains the other
    (SMTC may list every artist where the queue has the first, or the other way
    round), both compared case- and whitespace-insensitively. Brackets and
    dashes in a title do not count (#359): Spotify's API writes a version
    suffix in brackets, ``Song (Live at Home)``, where the desktop app's
    session has ``Song - Live at Home``. The words still do, so another version
    of the song is another track. An empty title or artist never matches."""

    def __init__(self, remember: int = OWN_TRACKS_REMEMBERED) -> None:
        self._tracks: deque[tuple[str, str]] = deque(maxlen=remember)

    def note(self, track: TrackRef) -> None:
        self._tracks.append((_norm_title(track.name), _norm(track.artist)))

    def matches(self, title: str, artist: str) -> bool:
        title, artist = _norm_title(title), _norm(artist)
        if not title or not artist:
            return False
        return any(
            name == title and bool(own) and (own in artist or artist in own)
            for name, own in self._tracks
        )


class OwnTrackRecordingDriver:
    """A :class:`~music_intel_mcp.replay_capture.ReplayDriver` that notes each
    track into ``own_tracks`` once the inner driver has accepted its play."""

    def __init__(self, inner, own_tracks: ReplayOwnTracks) -> None:
        self._inner = inner
        self._own = own_tracks

    def play(self, track: TrackRef) -> None:
        self._inner.play(track)
        self._own.note(track)

    def pause(self) -> None:
        self._inner.pause()


class SmtcYield:
    def __init__(
        self,
        read_smtc: Callable[[], Iterable[SmtcSessionView]],
        read_peaks: Callable[[], dict[str, float]],
        *,
        browser_stem: str,
        own_tracks: ReplayOwnTracks | None = None,
        quiet_resume_s: float = QUIET_RESUME_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read_smtc = read_smtc
        self._read_peaks = read_peaks
        self._stem = browser_stem.lower()
        self._own = own_tracks
        self._quiet_resume_s = quiet_resume_s
        self._clock = clock
        self._last_listening: float | None = None
        self.listening_app: str | None = None
        self.read_error: str | None = None
        """The last poll's read failure, ``None`` when it read cleanly (#311)."""

    def _listening(self) -> str | None:
        try:
            playing = [
                s.app_id
                for s in self._read_smtc()
                if s.playing and _app_stem(s.app_id) != self._stem and not self._is_own(s)
            ]
            if playing:
                peaks = {k.lower(): v for k, v in self._read_peaks().items()}
        except Exception as exc:  # noqa: BLE001 -- a failed read must not stall the run
            if self.read_error is None:  # log the change, not every poll
                logger.warning("SMTC/peak read failed (%s); treated as nobody listening", exc)
            self.read_error = f"{type(exc).__name__}: {exc}"
            return None
        self.read_error = None
        if not playing:
            return None
        for app_id in playing:
            stem = _app_stem(app_id)
            if stem not in peaks or peaks[stem] > PEAK_RENDERING:
                return app_id
        return None

    def _is_own(self, session: SmtcSessionView) -> bool:
        return self._own is not None and self._own.matches(session.title, session.artist)

    def should_pause(self) -> bool:
        now = self._clock()
        app = self._listening()
        if app is not None:
            self._last_listening = now
            self.listening_app = app
            return True
        if self._last_listening is not None and now - self._last_listening < self._quiet_resume_s:
            return True
        self._last_listening = None
        self.listening_app = None
        return False


class _Audibility(Protocol):
    def run(self) -> GuardResult: ...


class _Yield(Protocol):
    def should_pause(self) -> bool: ...


class ReplayGuards:
    """The ``control_source``: audibility first, then the SMTC yield. With no
    SMTC yield (``None``, #361) only the audibility check can pause the run."""

    def __init__(
        self,
        audibility: _Audibility,
        smtc_yield: _Yield | None,
        *,
        journal_path: Path | None,
        notifier: Notifier | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._audibility = audibility
        self._yield = smtc_yield
        self._journal_path = journal_path
        self._notifier = notifier
        self._now = now
        self._last: dict[str, bool] = {}
        self._read_failures = 0
        self._read_failure_logged: datetime | None = None

    def _write(self, guard: str, passed: bool, reason: str) -> None:
        if self._journal_path is None:
            return
        entry = {"ts": self._now().isoformat(), "guard": guard, "passed": passed, "reason": reason}
        self._journal_path.parent.mkdir(parents=True, exist_ok=True)
        with self._journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def _record(self, guard: str, passed: bool, reason: str) -> None:
        changed = self._last.get(guard) != passed
        self._last[guard] = passed
        if passed and not changed:
            return
        self._write(guard, passed, reason)

    def _record_smtc_read(self, error: str | None) -> None:
        """The SMTC read on record (#311): first failure, a reminder every
        :data:`READ_FAILURE_JOURNAL_EVERY_S` while it lasts, the recovery."""
        if error is None:
            if self._read_failures:
                self._write("smtc_read", True, f"reads again after {self._read_failures} failed")
            self._read_failures = 0
            self._read_failure_logged = None
            return
        self._read_failures += 1
        now = self._now()
        last = self._read_failure_logged
        if last is None or (now - last).total_seconds() >= READ_FAILURE_JOURNAL_EVERY_S:
            self._read_failure_logged = now
            self._write(
                "smtc_read",
                False,
                f"{error}; {self._read_failures} failed read(s) in a row, "
                "treated as nobody listening",
            )

    def __call__(self) -> ControlSignal:
        was_passing = self._last.get("audibility", True)
        result = self._audibility.run()
        self._record("audibility", result.passed, result.reason)
        if not result.passed:
            if was_passing:
                notify_safely(
                    self._notifier, "Replay paused: audibility check failed", result.reason
                )
            return "pause"
        if self._yield is None:
            return "continue"
        pause = self._yield.should_pause()
        app = getattr(self._yield, "listening_app", None)
        self._record_smtc_read(getattr(self._yield, "read_error", None))
        self._record(
            "smtc_yield", not pause, f"listening on {app}" if pause else "nobody listening"
        )
        return "pause" if pause else "continue"


def notify_safely(notifier: Notifier | None, title: str, message: str) -> None:
    """Show a notification; a failing notifier is logged, never raised."""
    if notifier is None:
        return
    try:
        notifier.notify(title, message)
    except Exception:  # noqa: BLE001
        logger.exception("notification failed: %s", title)


def toast_xml(title: str, message: str) -> str:
    return (
        '<toast><visual><binding template="ToastGeneric">'
        f"<text>{escape(title)}</text><text>{escape(message)}</text>"
        "</binding></visual></toast>"
    )


class WindowsToastNotifier:
    """Local Windows toast through winsdk (decision D24c)."""

    def __init__(self, app_id: str = TOAST_APP_ID) -> None:
        self._app_id = app_id

    def notify(self, title: str, message: str) -> None:  # pragma: no cover - Windows only
        from winsdk.windows.data.xml.dom import XmlDocument
        from winsdk.windows.ui.notifications import ToastNotification, ToastNotificationManager

        doc = XmlDocument()
        doc.load_xml(toast_xml(title, message))
        ToastNotificationManager.create_toast_notifier(self._app_id).show(ToastNotification(doc))


# --- Windows readers (Core Audio via pycaw/comtypes, SMTC via winsdk) -------


@contextlib.contextmanager
def com_thread_scope():  # pragma: no cover - Windows only
    """COM for one guard-read worker thread (#311): multithreaded apartment,
    so a WinRT completion (SMTC) needs no message pump on the thread, which
    Core Audio is fine with too. The reader's own COM objects are gone by the
    time the scope exits: :class:`BoundedReader` drops their frames inside it."""
    import ctypes

    ctypes.oledll.ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
    try:
        yield
    finally:
        ctypes.windll.ole32.CoUninitialize()


def _import_core_audio() -> None:  # pragma: no cover - Windows only
    """Import pycaw/comtypes before any guard worker reads through them (#354).

    ``comtypes`` initialises COM, single-threaded, on the thread that first
    imports it. A guard worker is already multithreaded (:func:`com_thread_scope`),
    so a first import there raised and every audibility poll failed. The import
    runs on a thread of its own: the caller's thread keeps whatever COM mode it
    has, and the import does not count against :data:`GUARD_READ_TIMEOUT_S`. An
    import that fails is left for the reads, which fail the check and journal why."""

    def load() -> None:
        try:
            import pycaw.api.audiopolicy
            import pycaw.pycaw  # noqa: F401
        except Exception:  # noqa: BLE001 -- the guard read reports it
            logger.warning("Core Audio import failed", exc_info=True)

    thread = threading.Thread(target=load, name="core-audio-import", daemon=True)
    thread.start()
    thread.join()


def _exe_stem(pid: int) -> str:  # pragma: no cover - Windows only
    import psutil

    try:
        return Path(psutil.Process(pid).name()).stem.lower()
    except psutil.Error:
        return ""


def _activate(device, interface):  # pragma: no cover - Windows only
    """``IMMDevice::Activate`` as ``interface``, holding its own reference.

    ``QueryInterface``, never ``ctypes.cast``: a cast wraps the same COM
    reference in a second Python owner, both release it when collected, and
    each guard poll over-released the interface until it was freed under the
    reader (an access violation in ``_ctypes.pyd`` mid-run)."""
    from comtypes import CLSCTX_ALL

    return device.Activate(interface._iid_, CLSCTX_ALL, None).QueryInterface(interface)


def _sessions(device):  # pragma: no cover - Windows only
    from pycaw.api.audiopolicy import IAudioSessionControl2, IAudioSessionManager2

    mgr = _activate(device, IAudioSessionManager2)
    enum = mgr.GetSessionEnumerator()
    for i in range(enum.GetCount()):
        ctl = enum.GetSession(i)
        yield ctl, ctl.QueryInterface(IAudioSessionControl2)


def read_default_endpoint() -> EndpointView:  # pragma: no cover - Windows only
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume, ISimpleAudioVolume

    device = AudioUtilities.GetDeviceEnumerator().GetDefaultAudioEndpoint(
        0, 1
    )  # eRender, eMultimedia
    volume = _activate(device, IAudioEndpointVolume)
    sessions = tuple(
        AudioSessionView(
            stem=_exe_stem(c2.GetProcessId()),
            active=c2.GetState() == 1,  # AudioSessionStateActive
            muted=bool(ctl.QueryInterface(ISimpleAudioVolume).GetMute()),
        )
        for ctl, c2 in _sessions(device)
    )
    return EndpointView(muted=bool(volume.GetMute()), sessions=sessions)


def read_render_peaks(
    samples: int = 5, interval_s: float = 0.01
) -> dict[str, float]:  # pragma: no cover
    """Exe stem -> highest peak over its active sessions on every active render
    endpoint, sampled ``samples`` times. A stem whose sessions are all inactive
    maps to 0.0, so "has sessions, renders nothing" differs from "unknown"."""
    from pycaw.pycaw import AudioUtilities, IAudioMeterInformation

    enumerator = AudioUtilities.GetDeviceEnumerator()
    devices = enumerator.EnumAudioEndpoints(0, 1)  # eRender, DEVICE_STATE_ACTIVE
    peaks: dict[str, float] = {}
    meters = []
    for i in range(devices.GetCount()):
        for ctl, c2 in _sessions(devices.Item(i)):
            stem = _exe_stem(c2.GetProcessId())
            if not stem:
                continue
            peaks.setdefault(stem, 0.0)
            if c2.GetState() == 1:
                meters.append((stem, ctl.QueryInterface(IAudioMeterInformation)))
    for _ in range(samples):
        for stem, meter in meters:
            peaks[stem] = max(peaks[stem], float(meter.GetPeakValue()))
        time.sleep(interval_s)
    return peaks


def read_smtc_sessions() -> list[SmtcSessionView]:  # pragma: no cover - Windows only
    from winsdk.windows.media.control import (
        GlobalSystemMediaTransportControlsSessionManager as SessionManager,
    )
    from winsdk.windows.media.control import (
        GlobalSystemMediaTransportControlsSessionPlaybackStatus as PlaybackStatus,
    )

    from .nowplaying import _await

    manager = _await(SessionManager.request_async())
    out = []
    for session in manager.get_sessions():
        info = session.get_playback_info()
        playing = info is not None and info.playback_status == PlaybackStatus.PLAYING
        title = artist = ""
        if playing:  # only a PLAYING session can yield, so only it needs a title (#310)
            props = _await(session.try_get_media_properties_async())
            title, artist = props.title or "", props.artist or ""
        out.append(
            SmtcSessionView(
                app_id=session.source_app_user_model_id,
                playing=playing,
                title=title,
                artist=artist,
            )
        )
    return out


def build_replay_guards(
    store: UserStore,
    *,
    browser_app_id: str,
    notifier: Notifier | None = None,
    own_tracks: ReplayOwnTracks | None = None,
    quiet_resume_s: float = QUIET_RESUME_S,
    yield_to_listening: bool = True,
) -> ReplayGuards:  # pragma: no cover - wires the Windows readers
    """The production guards for the replay browser named by its SMTC AUMID.
    ``own_tracks`` is the log the replay's driver notes its tracks into (#310);
    ``quiet_resume_s`` is how long the organic sessions must stay quiet before
    the SMTC yield lets the replay resume (#325). ``yield_to_listening`` false
    leaves the SMTC yield out: the replay has an account of its own (#361).
    Every Windows read is bounded (#311), each on its own COM-initialised
    worker thread."""
    _import_core_audio()
    stem = _app_stem(browser_app_id)

    def bounded(read, name: str) -> BoundedReader:
        return BoundedReader(read, name=name, thread_scope=com_thread_scope)

    smtc_yield = (
        SmtcYield(
            bounded(read_smtc_sessions, "SMTC"),
            bounded(read_render_peaks, "render peaks"),
            browser_stem=stem,
            own_tracks=own_tracks,
            quiet_resume_s=quiet_resume_s,
        )
        if yield_to_listening
        else None
    )
    return ReplayGuards(
        AudibilityCheck(bounded(read_default_endpoint, "default endpoint"), browser_stem=stem),
        smtc_yield,
        journal_path=replay_guard_journal_path(store),
        notifier=notifier,
    )
