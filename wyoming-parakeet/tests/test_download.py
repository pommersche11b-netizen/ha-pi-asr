"""Download/verify/extract units. No network, no real model files."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from wyoming_parakeet import download, models
from wyoming_parakeet.download import ModelDownloadError, ensure_model, sha256_of


def _make_archive(path: Path, *, members: dict[str, bytes], top: str) -> bytes:
    """Write a .tar.bz2 with ``members`` under directory ``top``; return its bytes."""
    with tarfile.open(path, "w:bz2") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(f"{top}/{name}")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return path.read_bytes()


def _fake_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, archive_bytes: bytes
):
    """Patch VARIANTS so ``variant`` resolves to a local archive."""
    stem = "fake-model-dir"
    spec = models.Variant(
        key="tdt-int8",
        archive=f"{stem}.tar.bz2",
        sha256=hashlib.sha256(archive_bytes).hexdigest(),
        size_bytes=len(archive_bytes),
        kind="transducer",
    )
    monkeypatch.setitem(models.VARIANTS, "tdt-int8", spec)
    monkeypatch.setattr(models, "DEFAULT_VARIANT", "tdt-int8")
    return spec, stem


class _BytesResponse:
    def __init__(self, payload: bytes) -> None:
        self._buffer = io.BytesIO(payload)
        self.headers = {"Content-Length": str(len(payload))}

    def read(self, size: int = -1) -> bytes:
        return self._buffer.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serve(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    monkeypatch.setattr(
        download.urllib.request, "urlopen", lambda *a, **k: _BytesResponse(payload)
    )


def test_sha256_of_known_bytes(tmp_path: Path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"hello")
    assert sha256_of(path) == hashlib.sha256(b"hello").hexdigest()


def test_idempotent_skip_never_touches_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    target = model_dir / "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"
    target.mkdir(parents=True)
    (target / "tokens.txt").write_text("a 0\n")

    def _boom(*args, **kwargs):
        raise AssertionError("network must not be used when the model is present")

    monkeypatch.setattr(download.urllib.request, "urlopen", _boom)
    assert ensure_model(model_dir, "tdt-int8") == target


def test_hash_mismatch_is_rejected_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    junk = b"not the archive you are looking for"
    spec, stem = _fake_variant(tmp_path, monkeypatch, b"")
    # Deliberately wrong digest on the variant.
    monkeypatch.setitem(
        models.VARIANTS,
        "tdt-int8",
        models.Variant(
            key=spec.key,
            archive=spec.archive,
            sha256="0" * 64,
            size_bytes=1,
            kind="transducer",
        ),
    )
    _serve(monkeypatch, junk)

    with pytest.raises(ModelDownloadError, match="SHA-256"):
        ensure_model(model_dir, "tdt-int8")

    assert not (model_dir / stem).exists()
    assert list(model_dir.glob("*.tar.bz2")) == []
    assert list(model_dir.glob(".download-*")) == []


def test_traversal_member_cannot_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "evil.tar.bz2"
    with tarfile.open(archive, "w:bz2") as tar:
        info = tarfile.TarInfo("../evil.txt")
        payload = b"pwned"
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    data = archive.read_bytes()

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _fake_variant(tmp_path, monkeypatch, data)
    _serve(monkeypatch, data)

    with pytest.raises(ModelDownloadError):
        ensure_model(model_dir, "tdt-int8")

    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path.parent / "evil.txt").exists()


def test_happy_path_extracts_and_removes_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "m.tar.bz2"
    top = "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"
    data = _make_archive(
        archive,
        members={
            "tokens.txt": b"a 0\n",
            "encoder.int8.onnx": b"\x00" * 8,
            "test_wavs/0.wav": b"RIFF",
        },
        top=top,
    )
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _fake_variant(tmp_path, monkeypatch, data)
    _serve(monkeypatch, data)

    target = ensure_model(model_dir, "tdt-int8")

    # Installed under the variant stem (what every other module looks up),
    # even though the archive's inner directory had a different name.
    assert target == model_dir / "fake-model-dir"
    assert (target / "tokens.txt").is_file()
    assert (target / "encoder.int8.onnx").is_file()
    assert (target / "test_wavs" / "0.wav").is_file()
    assert list(model_dir.glob("*.tar.bz2")) == []
    assert not list(model_dir.glob(".extract-*"))


def test_download_disabled_raises_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*args, **kwargs):
        raise AssertionError("network must not be used when downloads are disabled")

    monkeypatch.setattr(download.urllib.request, "urlopen", _boom)
    with pytest.raises(ModelDownloadError, match="disabled"):
        ensure_model(tmp_path / "models", "tdt-int8", allow_download=False)


def test_unknown_variant_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        ensure_model(tmp_path, "nope-int4")


def test_variant_table_matches_spec() -> None:
    assert set(models.VARIANTS) == {
        "tdt-int8",
        "ctc-int8",
        "tdt-fp32",
        "ctc-fp32",
        "parakeet-v3-int8",
        "canary-int8",
        "nemotron-int8",
    }
    assert models.VARIANTS["nemotron-int8"].kind == "streaming"
    assert models.VARIANTS["nemotron-int8"].sha256.startswith("78e2b79f")
    assert models.VARIANTS["parakeet-v3-int8"].sha256.startswith("1495e91b")
    assert models.VARIANTS["canary-int8"].sha256.startswith("7a38ed8b")
    assert models.VARIANTS["canary-int8"].kind == "canary"
    assert models.DEFAULT_VARIANT == "tdt-int8"
    assert models.VARIANTS["tdt-int8"].sha256.startswith("f628312e")
    assert models.VARIANTS["ctc-int8"].sha256.startswith("17f94500")
    assert models.VARIANTS["tdt-int8"].kind == "transducer"
    assert models.VARIANTS["ctc-int8"].kind == "ctc"
    assert models.model_display_name("ctc-int8") == "parakeet-tdt_ctc-110m-ctc-int8"


def test_file_discovery_prefers_int8_and_rejects_missing(tmp_path: Path) -> None:
    (tmp_path / "encoder.onnx").write_bytes(b"fp32")
    (tmp_path / "encoder.int8.onnx").write_bytes(b"int8")
    assert models._pick(tmp_path, "encoder", int8=True).name == "encoder.int8.onnx"
    assert models._pick(tmp_path, "encoder", int8=False).name == "encoder.onnx"

    with pytest.raises(FileNotFoundError, match="joiner"):
        models._pick(tmp_path, "joiner", int8=True)


class _FakeCanaryRecognizer:
    """Stands in for sherpa_onnx.OfflineRecognizer to observe language switches."""

    def __init__(self) -> None:
        from types import SimpleNamespace

        canary = SimpleNamespace(src_lang="en", tgt_lang="en")
        self.config = SimpleNamespace(model_config=SimpleNamespace(canary=canary))
        self.applied: list[str] = []
        self.recognizer = SimpleNamespace(
            set_config=lambda cfg: self.applied.append(cfg.model_config.canary.src_lang)
        )

    def create_stream(self):
        from types import SimpleNamespace

        return SimpleNamespace(
            accept_waveform=lambda rate, samples: None,
            result=SimpleNamespace(text=" hallo "),
        )

    def decode_stream(self, stream) -> None:
        pass


def test_canary_switches_language_only_when_it_changes() -> None:
    import numpy as np

    fake = _FakeCanaryRecognizer()
    transcriber = models.CanaryTranscriber(fake, "canary-int8")
    audio = np.ones(160, dtype=np.float32)

    assert transcriber.transcribe(audio, 16000, "de-DE") == "hallo"
    transcriber.transcribe(audio, 16000, "de")
    transcriber.transcribe(audio, 16000, "nl")  # unsupported -> en
    transcriber.transcribe(audio, 16000, None)

    assert fake.applied == ["de", "en"]
    assert fake.config.model_config.canary.tgt_lang == "en"
