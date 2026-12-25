"""Pinned model files: download, hash check, retry (packaged collector)."""

from __future__ import annotations

import hashlib

import pytest

from music_intel_mcp.inference import _DISCOGS_EFFNET_DEFAULT_FILENAME
from music_intel_mcp.model_files import (
    MODEL_FILES,
    ModelDownloadError,
    ModelFile,
    ensure_model_files,
    missing_model_files,
)

_BODIES = {"https://example.test/a": b"model a", "https://example.test/b": b"labels b"}
_FILES = tuple(
    ModelFile(name, f"https://example.test/{key}", hashlib.sha256(body).hexdigest())
    for (name, key), body in zip([("a.onnx", "a"), ("b.json", "b")], _BODIES.values(), strict=True)
)


def _fetch(url, target):
    target.write_bytes(_BODIES[url])


def test_the_pinned_file_is_the_one_inference_loads():
    [spec] = MODEL_FILES
    assert spec.name == _DISCOGS_EFFNET_DEFAULT_FILENAME
    assert spec.url.startswith("https://essentia.upf.edu/models/")
    assert spec.url.endswith(f"/{spec.name}")


def test_fetches_only_what_is_missing_or_wrong(tmp_path):
    (tmp_path / "a.onnx").write_bytes(b"model a")
    (tmp_path / "b.json").write_bytes(b"cut o")  # an interrupted copy
    asked = []

    ensure_model_files(tmp_path, files=_FILES, fetch=_fetch, on_file=asked.append)

    assert asked == ["b.json"]
    assert (tmp_path / "b.json").read_bytes() == b"labels b"
    assert missing_model_files(tmp_path, _FILES) == []


def test_a_wrong_file_never_gets_the_models_name(tmp_path):
    def wrong(_url, target):
        target.write_bytes(b"<html>moved</html>")

    with pytest.raises(ModelDownloadError, match=r"a\.onnx: the file at .* has SHA-256"):
        ensure_model_files(tmp_path, files=_FILES, fetch=wrong)

    assert list(tmp_path.iterdir()) == []


def test_a_download_that_breaks_off_leaves_nothing_and_can_be_repeated(tmp_path):
    def broken(_url, target):
        target.write_bytes(b"mod")
        raise ConnectionError("reset")

    with pytest.raises(ModelDownloadError, match=r"a\.onnx: ConnectionError: reset"):
        ensure_model_files(tmp_path, files=_FILES, fetch=broken)
    assert list(tmp_path.iterdir()) == []

    ensure_model_files(tmp_path, files=_FILES, fetch=_fetch)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.onnx", "b.json"]


def test_http_fetch_refuses_an_error_page(tmp_path):
    import respx

    with respx.mock:
        respx.get("https://example.test/a").respond(404, text="gone")
        with pytest.raises(ModelDownloadError, match="404"):
            ensure_model_files(tmp_path, files=_FILES[:1])
        respx.get("https://example.test/a").respond(200, content=b"model a")
        ensure_model_files(tmp_path, files=_FILES[:1])
    assert (tmp_path / "a.onnx").read_bytes() == b"model a"
