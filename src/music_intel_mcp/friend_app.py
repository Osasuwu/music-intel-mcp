"""The collector a friend runs (#265): one question at the first start, then a
tray icon. It records whole tracks from the Spotify app and sends their
embeddings to the shared base (``docs/domain/shared-embedding-base.md``).

:class:`FriendCollector` holds everything that can go wrong and has no UI.
Below it are the Windows parts: the icon, the message boxes, the start at
login. Everything the app keeps is in one folder (``resources.app_home``).
"""

from __future__ import annotations

import contextlib
import json
import logging
import random
import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import __version__
from .chromaprint_fpcalc import compute_raw_fingerprint
from .friend_window import (
    APP_TITLE,
    CONSENT_VERSION,
    ask_consent,
    fields_sent,
    parse_code,
)
from .inference import EMBEDDING_SPACE_VERSION
from .resources import SharedBaseAddress, app_home, shared_base_address
from .shared_base import (
    CodeNotAccepted,
    HttpSharedBase,
    SentLedger,
    SharedBase,
    SharedBaseUnavailable,
    analysis_items,
    send_pending,
)
from .store import UserStore
from .track_capture import POLL_S, Embed, Playback, TrackCollector

log = logging.getLogger(__name__)

_HOUR = 3600.0
_AFTER_ERROR_S = 10.0  # a fault that stays must not fill the log


class FriendState:
    """What the app remembers between starts, as files in its folder."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self._consent = home / "consent.json"
        self._code = home / "invite-code.txt"  # written by the installer
        self._paused = home / "paused"

    @property
    def agreed(self) -> bool:
        """To the text as it reads now, not to an earlier one."""
        try:
            return json.loads(self._consent.read_text(encoding="utf-8"))["version"] == (
                CONSENT_VERSION
            )
        except (OSError, ValueError, KeyError, TypeError):
            return False

    @property
    def code(self) -> str | None:
        try:
            return parse_code(self._code.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def agree(self, code: str | None) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        if code is not None:
            self._code.write_text(code, encoding="utf-8")
        note = {"version": CONSENT_VERSION, "at": datetime.now(UTC).isoformat()}
        self._consent.write_text(json.dumps(note), encoding="utf-8")

    def withdraw(self) -> None:
        self._consent.unlink(missing_ok=True)
        self._code.unlink(missing_ok=True)

    @property
    def paused(self) -> bool:
        return self._paused.exists()

    @paused.setter
    def paused(self, value: bool) -> None:
        if value:
            self._paused.touch()
        else:
            self._paused.unlink(missing_ok=True)

    @property
    def data_root(self) -> Path:
        """A folder per embedding space: after a model change the tracks are
        recorded again instead of being taken for done."""
        return self.home / "data" / EMBEDDING_SPACE_VERSION


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


class FriendCollector:
    """Two loops, one that records and one that sends, and what they are at."""

    def __init__(
        self,
        *,
        state: FriendState,
        base: SharedBase,
        playback: Playback,
        prepare: Callable[[], Embed],
        fingerprint=compute_raw_fingerprint,
        on_change: Callable[[], None] = lambda: None,
        uniform: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if not state.agreed:
            raise RuntimeError("the person has not agreed: nothing may be recorded")
        self.state = state
        self._base = base
        self._playback = playback
        self._prepare = prepare
        self._fingerprint = fingerprint
        self.on_change = on_change
        self._uniform = uniform
        self._stop = threading.Event()
        self._wake = threading.Event()  # ends the sender's wait early
        self._store = UserStore(root=state.data_root)
        self._ledger = SentLedger(state.data_root / "shared_base" / "sent.jsonl")
        self._ended: str | None = None  # why there will be no more recording
        self._trouble: str | None = "готовлюсь"

    # -- what the tray shows ------------------------------------------------ #

    @property
    def ended(self) -> bool:
        return self._ended is not None

    def status(self) -> str:
        if self._ended is not None:
            return self._ended
        if self.state.paused:
            return "На паузе"
        if self._trouble is not None:
            return self._trouble[0].upper() + self._trouble[1:]
        return f"Слушаю Spotify. Отправлено треков: {len(self.sent())}"

    def sent(self) -> list[str]:
        return [
            f"{entry.artist} — {entry.title}"
            for entry in self._ledger.entries()
            if entry.status == "taken"
        ]

    # -- control ------------------------------------------------------------ #

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def set_paused(self, value: bool) -> None:
        self.state.paused = value
        if not value:
            self._wake.set()
        self.on_change()

    def forget(self) -> int:
        """Delete from the base what this code sent, end the code and take the
        consent back. Raises when the base cannot be reached: nothing is
        changed then."""
        deleted = self._base.forget()
        self.state.withdraw()
        self.stop()
        return deleted

    def _active(self) -> bool:
        return not self._stop.is_set() and self._ended is None and not self.state.paused

    def _end(self, reason: str) -> None:
        log.warning("ended: %s", reason)
        self._ended = reason
        self.on_change()

    def _set_trouble(self, trouble: str | None) -> None:
        if trouble != self._trouble:
            self._trouble = trouble
            self.on_change()

    # -- recording ---------------------------------------------------------- #

    def run_recording(self) -> None:
        embed = self._prepare_until_ready()
        if embed is None:
            return
        collector = TrackCollector(
            playback=self._playback,
            store=self._store,
            embed=embed,
            fingerprint=self._fingerprint,
            active=self._active,
        )
        while not self._stop.wait(POLL_S):
            if not self._active():
                continue
            try:
                outcome = collector.poll()
            except Exception:
                # One track, or one refused call of Windows, must not end it.
                log.exception("a track was lost")
                self._set_trouble("не получается записать звук, пробую дальше")
                self._stop.wait(_AFTER_ERROR_S)
                continue
            if outcome is not None:
                log.info("track: %s", outcome)
            if outcome == "recorded":
                self._set_trouble(None)

    def _prepare_until_ready(self) -> Embed | None:
        """The model comes from the network at the first start."""
        while True:
            try:
                embed = self._prepare()
            except Exception:
                log.exception("not ready")
                self._set_trouble("не удалось скачать модель, попробую ещё раз")
                if self._stop.wait(self._uniform(60, 300)):
                    return None
            else:
                self._set_trouble(None)
                return embed

    # -- sending ------------------------------------------------------------ #

    def run_sending(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            try:
                delay = self.send_once()
            except Exception:
                log.exception("sending failed")
                delay = _HOUR
            if self._ended is not None:
                return
            self._wake.wait(delay)

    def send_once(self) -> float:
        """One visit to the base. Returns the seconds until the next one: a
        few a day, at random, so that the arrival of rows does not follow the
        listening."""
        if self.state.paused:
            return _HOUR
        try:
            hello = self._base.hello()
            if not hello.active:
                raise CodeNotAccepted
            if _version(__version__) < _version(hello.min_app_version):
                self._end("Нужна новая версия программы")
                return 0.0
            report = send_pending(
                self._base,
                self._ledger,
                analysis_items(
                    self._store.audio_analysis_dir, self._store.fingerprints_dir, tag="root"
                ),
                app_version=__version__,
                should_stop=lambda: not self._active(),
            )
        except CodeNotAccepted:
            self._end("Код больше не действует")
            return 0.0
        except SharedBaseUnavailable as exc:
            log.info("base unavailable: %s", exc)
            return self._uniform(0.5 * _HOUR, _HOUR)
        log.info("sent %d, refused %s, waiting %s", report.taken, report.refused, report.waiting)
        self.on_change()
        return self._uniform(2 * _HOUR, 5 * _HOUR)


# --------------------------------------------------------------------------- #
# Windows
# --------------------------------------------------------------------------- #

_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_RUN_VALUE = "MusicIntelCollector"  # the same as in packaging/collector.iss
_MUTEX = "Local\\music-intel-collector"
_ERROR_ALREADY_EXISTS = 183


def _message(text: str, *, question: bool = False) -> bool:
    """A native message box. True for "Yes"."""
    import ctypes

    icon_and_buttons = (0x4 | 0x20 | 0x100) if question else 0x40  # default button: No
    topmost = 0x40000
    answer = ctypes.windll.user32.MessageBoxW(None, text, APP_TITLE, icon_and_buttons | topmost)
    return answer == 6


def _first_instance() -> bool:
    """Takes the app's mutex; Windows gives it back when the process ends."""
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW(None, False, _MUTEX)
    return ctypes.get_last_error() != _ERROR_ALREADY_EXISTS


def _start_at_login(on: bool) -> None:
    import sys
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _RUN_KEY) as key:
        if on:
            winreg.SetValueEx(key, _RUN_VALUE, 0, winreg.REG_SZ, f'"{sys.executable}"')
            return
        with contextlib.suppress(FileNotFoundError):
            winreg.DeleteValue(key, _RUN_VALUE)


def _log_to(home: Path) -> None:
    """Outcomes and errors, no track names: a friend can send this file."""
    home.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        home / "collector.log", maxBytes=500_000, backupCount=1, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    package = logging.getLogger("music_intel_mcp")
    package.addHandler(handler)
    package.setLevel(logging.INFO)


def _prepare_model() -> Embed:
    from .inference import DiscogsEffnetOnnxModel
    from .model_files import ensure_model_files
    from .resources import models_dir
    from .track_capture import SmallBatchEmbedder

    ensure_model_files(models_dir())
    return SmallBatchEmbedder(DiscogsEffnetOnnxModel())


def _base(address: SharedBaseAddress, code: str) -> HttpSharedBase:
    return HttpSharedBase(url=address.url, key=address.key, code=code)


def write_sent_list(collector: FriendCollector) -> Path:
    tracks = collector.sent()
    lines = ["О каждом треке отправлено:", *fields_sent(), "", f"Треков: {len(tracks)}", *tracks]
    path = collector.state.home / "sent.txt"
    # The mark at the start makes every Notepad read it as UTF-8.
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return path


def _show_sent(collector: FriendCollector) -> None:
    import os

    os.startfile(write_sent_list(collector))


def _run_tray(collector: FriendCollector, owner: str) -> None:
    import pystray
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((8, 8, 56, 56), fill="#2b67c6")

    def on_forget(icon, _item) -> None:
        if not _message(
            "Удалить из общей базы то, что ты отправил за последние 30 дней, и отключиться?\n\n"
            "Код перестанет действовать, программа больше не запустится сама.",
            question=True,
        ):
            return
        try:
            deleted = collector.forget()
        except (SharedBaseUnavailable, CodeNotAccepted) as exc:
            log.warning("forget failed: %s", type(exc).__name__)
            _message(f"Не получилось: база не отвечает. Попробуй позже или напиши: {owner}.")
            return
        _start_at_login(False)
        _message(f"Готово, удалено записей: {deleted}. Программу можно удалить в Параметрах.")
        icon.stop()

    def on_quit(icon, _item) -> None:
        icon.stop()

    icon = pystray.Icon(
        "music-intel",
        icon=image,
        title=APP_TITLE,
        menu=pystray.Menu(
            pystray.MenuItem(lambda _item: collector.status(), None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Пауза",
                lambda _icon, item: collector.set_paused(not item.checked),
                checked=lambda _item: collector.state.paused,
            ),
            pystray.MenuItem("Что отправлено", lambda _icon, _item: _show_sent(collector)),
            pystray.MenuItem("Удалить отправленное и отключиться…", on_forget),
            pystray.MenuItem("Выход", on_quit),
        ),
    )
    announced = False

    def on_change() -> None:
        nonlocal announced
        icon.update_menu()
        if collector.ended and not announced:
            announced = True
            icon.notify(f"{collector.status()}. Новый файл даст {owner}.", APP_TITLE)

    recording = threading.Thread(target=collector.run_recording, daemon=True)
    sending = threading.Thread(target=collector.run_sending, daemon=True)

    def on_start(icon) -> None:
        icon.visible = True
        collector.on_change = on_change
        recording.start()
        sending.start()

    icon.run(setup=on_start)
    collector.stop()
    recording.join(timeout=10)  # it ends the loopback helper on its way out


def run() -> int:
    """The app, from the first question to the icon."""
    if not _first_instance():
        _message("Программа уже работает: значок у часов, иногда под стрелкой.")
        return 0
    address = shared_base_address()
    if address is None:
        _message("В этой сборке нет адреса общей базы, отправлять некуда.")
        return 1
    state = FriendState(app_home())
    _log_to(state.home)
    log.info("start, version %s", __version__)
    if not state.agreed or state.code is None:
        answer = ask_consent(address.owner, need_code=state.code is None)
        if not answer.agreed:
            log.info("declined")
            _start_at_login(False)  # so that it does not ask at every login
            return 0
        state.agree(answer.code)
        _start_at_login(True)
    from .track_capture import SpotifyDesktop

    collector = FriendCollector(
        state=state,
        base=_base(address, state.code),
        playback=SpotifyDesktop(),
        prepare=_prepare_model,
    )
    _run_tray(collector, address.owner)
    log.info("stop")
    return 0


def forget_and_leave() -> int:
    """``--forget``, for the uninstaller. 0: the base has none of this PC's
    recent records any more, or never had. 1: it did not answer, or the code
    had been ended by the owner, who can still delete them."""
    state, address = FriendState(app_home()), shared_base_address()
    if address is None or state.code is None:
        return 0
    try:
        _base(address, state.code).forget()
    except (CodeNotAccepted, SharedBaseUnavailable):
        return 1
    state.withdraw()
    return 0
