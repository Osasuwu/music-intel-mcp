"""What a friend reads before anything is recorded, and the window that shows it.

The text is the whole agreement, so it is kept next to the code that has to
match it: :data:`FIELD_LINES` names every field of
:class:`~music_intel_mcp.shared_base.WireRecord`, and a test fails when a
field is added without a line here. A change of meaning raises
:data:`CONSENT_VERSION`, and then the app asks again.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .shared_base import CODE_ALPHABET, CODE_LENGTH

APP_TITLE = "Сборщик музыки"
CONSENT_VERSION = 1

_NAME = "название и исполнитель, как их показывает Spotify"
_SOUND = "числовое описание звучания и отпечаток звука: музыку из них не восстановить"
_NOTES = "служебные пометки: какая часть трека описана и какой версией программы"

FIELD_LINES: dict[str, str] = {
    "track_key": _NAME,
    "title": _NAME,
    "artist": _NAME,
    "embedding": _SOUND,
    "fingerprint": _SOUND,
    "model_version": _NOTES,
    "capture_source": _NOTES,
    "window_start_s": _NOTES,
    "window_len_s": _NOTES,
    "gain_mode": _NOTES,
}


def fields_sent() -> list[str]:
    return [f"• {line}" for line in dict.fromkeys(FIELD_LINES.values())]


def consent_sections(owner: str) -> list[tuple[str, list[str]]]:
    """The text as headed blocks. ``owner`` is who runs the base, as the build
    names them."""
    return [
        (
            "Что делает программа",
            [
                "Пока ты слушаешь Spotify на этом компьютере, она слушает звук самого Spotify, "
                "описывает трек числами и отправляет описание в общую базу. Базу ведёт "
                f"{owner}. Звук остаётся в памяти и на диск не пишется."
            ],
        ),
        ("Что уходит о каждом треке", fields_sent()),
        (
            "Что не уходит",
            ["Время прослушивания, аккаунт Spotify, громкость, звук других программ и микрофон."],
        ),
        (
            "Что стоит знать",
            [
                "• 30 дней база помнит, какие записи пришли от тебя и в какой день: "
                f"{owner} это видит и может их удалить, если попросишь. Потом эта связь "
                "стирается, и найти твои записи уже нельзя.",
                "• Подкасты короче 15 минут, свои файлы в Spotify и приватный сеанс программа не "
                "отличает от обычной музыки. На это время есть пауза.",
                "• Правила Spotify запрещают записывать звук. Если Spotify решит за это наказать, "
                "пострадает твой аккаунт.",
                "• Программа запускается вместе с Windows и один раз скачает модель, 18 МБ. "
                "Пауза, список отправленного и удаление есть в меню значка у часов.",
                "• Сервер базы, как любой сайт, видит твой IP-адрес.",
            ],
        ),
    ]


def parse_code(text: str) -> str | None:
    """The code in what a person pasted, or ``None``."""
    code = text.strip().lower()
    if len(code) == CODE_LENGTH and set(code) <= set(CODE_ALPHABET):
        return code
    return None


@dataclass(frozen=True)
class Answer:
    agreed: bool
    code: str | None = None


def ask_consent(
    owner: str, *, need_code: bool, on_ready: Callable[..., None] | None = None
) -> Answer:
    """Show the text and wait. Closing the window is a no."""
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title(APP_TITLE)
    root.resizable(False, False)
    body = ttk.Frame(root, padding=24)
    body.grid()
    width = int(root.winfo_fpixels("6i"))

    for heading, paragraphs in consent_sections(owner):
        ttk.Label(body, text=heading, font=("Segoe UI", 11, "bold")).grid(sticky="w", pady=(0, 4))
        for paragraph in paragraphs:
            ttk.Label(body, text=paragraph, font=("Segoe UI", 10), wraplength=width).grid(
                sticky="w", pady=(0, 4)
            )
        ttk.Frame(body, height=8).grid()

    code_text = tk.StringVar()
    problem = tk.StringVar()
    if need_code:
        ttk.Label(body, text=f"Личный код. Его даёт {owner}:", font=("Segoe UI", 10, "bold")).grid(
            sticky="w"
        )
        entry = ttk.Entry(body, textvariable=code_text, width=36, font=("Consolas", 11))
        entry.grid(sticky="w", pady=4)
        ttk.Label(body, textvariable=problem, foreground="#b00020").grid(sticky="w")

    answer = Answer(agreed=False)

    def agree() -> None:
        nonlocal answer
        code = parse_code(code_text.get()) if need_code else None
        if need_code and code is None:
            problem.set("Это не код: в нём 26 латинских букв и цифр.")
            return
        answer = Answer(agreed=True, code=code)
        root.destroy()

    buttons = ttk.Frame(body)
    buttons.grid(sticky="e", pady=(8, 0))
    ttk.Button(buttons, text="Не надо", command=root.destroy).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(buttons, text="Включить", command=agree, default="active").grid(row=0, column=1)

    root.update_idletasks()
    left = (root.winfo_screenwidth() - root.winfo_reqwidth()) // 2
    top = max(0, (root.winfo_screenheight() - root.winfo_reqheight()) // 3)
    root.geometry(f"+{left}+{top}")
    root.lift()
    if on_ready is not None:
        root.after(200, lambda: on_ready(root, agree, code_text))
    root.mainloop()
    return answer
