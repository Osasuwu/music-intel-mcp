"""The four model files the collector needs, pinned by SHA-256, and their
download from the publisher.

The models are MTG's (CC BY-NC-ND 4.0) and this project never redistributes
them (``docs/domain/continuous-capture-desktop-app.md``): nothing here or in
the packaged app carries a copy. :func:`ensure_model_files` has the user's own
machine fetch them from essentia.upf.edu, the address MTG publishes them at.

Each ``.onnx`` needs its ``.json`` sidecar: without the label list the
classifier's tags are named ``label_0`` … (``inference._load_labels``).

A file counts as present only when its hash matches, so a download cut off
halfway, or a file the publisher replaced, is never loaded as a model.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_BASE_URL = "https://essentia.upf.edu/models"
_EFFNET_URL = f"{_BASE_URL}/feature-extractors/discogs-effnet"
_TOP50_URL = f"{_BASE_URL}/classification-heads/mtg_jamendo_top50tags"

_CHUNK = 1 << 16
_TIMEOUT_S = 60.0


class ModelDownloadError(RuntimeError):
    """A model file could not be fetched, or what arrived is not the pinned
    file. Nothing was left under the model's name; the caller may retry."""


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str


# Hashes of the files as the publisher served them on 2026-12-25.
MODEL_FILES: tuple[ModelFile, ...] = (
    ModelFile(
        "discogs-effnet-bsdynamic-1.onnx",
        f"{_EFFNET_URL}/discogs-effnet-bsdynamic-1.onnx",
        "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c",
    ),
    ModelFile(
        "discogs-effnet-bsdynamic-1.json",
        f"{_EFFNET_URL}/discogs-effnet-bsdynamic-1.json",
        "a2e85b2e7372d5f8e0f35bdd6aeae1139f101087d183d0b2fb60b0ea0f01a0ff",
    ),
    ModelFile(
        "mtg_jamendo_top50tags-discogs-effnet-1.onnx",
        f"{_TOP50_URL}/mtg_jamendo_top50tags-discogs-effnet-1.onnx",
        "4a02efe69b4b8e64cfcbe2025f6e7307377cae9e8b6d766b9e12148ca69beac6",
    ),
    ModelFile(
        "mtg_jamendo_top50tags-discogs-effnet-1.json",
        f"{_TOP50_URL}/mtg_jamendo_top50tags-discogs-effnet-1.json",
        "379441a7b9a857c0b0eab0bd5115fd2c845009b25a0a6cc80494ac57eaa15d61",
    ),
)

Fetch = Callable[[str, Path], None]
"""``fetch(url, target)``: write the body of ``url`` to ``target``."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def missing_model_files(
    directory: Path, files: tuple[ModelFile, ...] = MODEL_FILES
) -> list[ModelFile]:
    """The files that are not there or do not match their pinned hash."""
    return [
        spec
        for spec in files
        if not (directory / spec.name).is_file() or _sha256(directory / spec.name) != spec.sha256
    ]


def _http_fetch(url: str, target: Path) -> None:
    import httpx

    with (
        httpx.stream("GET", url, timeout=_TIMEOUT_S, follow_redirects=True) as resp,
        target.open("wb") as fh,
    ):
        resp.raise_for_status()
        for chunk in resp.iter_bytes(_CHUNK):
            fh.write(chunk)


def ensure_model_files(
    directory: Path,
    *,
    files: tuple[ModelFile, ...] = MODEL_FILES,
    fetch: Fetch = _http_fetch,
    on_file: Callable[[str], None] | None = None,
) -> None:
    """Fetch every file that is missing or does not match. A file appears
    under its own name only after its hash has been checked (temp file in the
    same folder, then ``os.replace``). Raises :class:`ModelDownloadError` on
    the first one that fails; files already fetched stay."""
    directory.mkdir(parents=True, exist_ok=True)
    for spec in missing_model_files(directory, files):
        if on_file is not None:
            on_file(spec.name)
        fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=".download-")
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            try:
                fetch(spec.url, tmp)
            except Exception as exc:
                raise ModelDownloadError(f"{spec.name}: {type(exc).__name__}: {exc}") from exc
            got = _sha256(tmp)
            if got != spec.sha256:
                raise ModelDownloadError(
                    f"{spec.name}: the file at {spec.url} has SHA-256 {got}, expected {spec.sha256}"
                )
            os.replace(tmp, directory / spec.name)
        finally:
            tmp.unlink(missing_ok=True)
