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
    (target / "encoder.int8.onnx").write_bytes(b"\x00" * 8)

    def _boom(*args, **kwargs):
        raise AssertionError("network must not be used when the model is present")

    monkeypatch.setattr(download.urllib.request, "urlopen", _boom)
    assert ensure_model(model_dir, "tdt-int8") == target


def test_archive_without_a_nonempty_onnx_is_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "m.tar.bz2"
    top = "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"
    data = _make_archive(
        archive,
        members={
            "tokens.txt": b"a 0\n",
            "encoder.int8.onnx": b"\x00" * 8,
        },
        top=top,
    )
    model_dir = tmp_path / "models"
    target = model_dir / "fake-model-dir"
    target.mkdir(parents=True)
    (target / "tokens.txt").write_text("a 0\n")
    (target / "encoder.int8.onnx").write_bytes(b"")  # truncated leftovers
    _fake_variant(tmp_path, monkeypatch, data)
    _serve(monkeypatch, data)

    assert ensure_model(model_dir, "tdt-int8") == target
    assert (target / "encoder.int8.onnx").stat().st_size == 8


def test_tokens_only_archive_is_not_ready(tmp_path: Path) -> None:
    target = tmp_path / "m"
    target.mkdir()
    (target / "tokens.txt").write_text("a 0\n")
    (target / "other.txt").write_text("x")
    assert not download._is_ready(target)


def test_stale_staging_is_pruned_even_when_model_is_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    target = model_dir / "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"
    target.mkdir(parents=True)
    (target / "tokens.txt").write_text("a 0\n")
    (target / "encoder.int8.onnx").write_bytes(b"\x00" * 8)
    for leftover in (".vad-dead", ".speaker-dead", ".files-dead", ".download-dead"):
        (model_dir / leftover).write_bytes(b"x")

    def _boom(*args, **kwargs):
        raise AssertionError("model is ready; no download expected")

    monkeypatch.setattr(download.urllib.request, "urlopen", _boom)
    assert ensure_model(model_dir, "tdt-int8") == target
    assert not [p for p in model_dir.iterdir() if p.name.startswith(".")]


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
        "cohere-nano-int8",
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


def _cohere_variant(
    monkeypatch: pytest.MonkeyPatch, payloads: dict[str, bytes], *, bad: str = ""
) -> models.Variant:
    files = tuple(
        models.ModelFile(
            name,
            hashlib.sha256(b"tampered" if name == bad else data).hexdigest(),
            len(data),
        )
        for name, data in payloads.items()
    )
    spec = models.Variant(
        key="cohere-nano-int8",
        size_bytes=sum(f.size_bytes for f in files),
        kind="cohere",
        directory="fake-cohere",
        files_url="https://example.invalid/repo/resolve/abc",
        files=files,
    )
    monkeypatch.setitem(models.VARIANTS, "cohere-nano-int8", spec)
    return spec


def _serve_files(monkeypatch: pytest.MonkeyPatch, payloads: dict[str, bytes]):
    requested: list[str] = []

    def fake_urlopen(url, *args, **kwargs):
        requested.append(url)
        return _BytesResponse(payloads[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    return requested


_COHERE_FILES = {
    "encoder.onnx": b"enc",
    "encoder.onnx.data": b"E" * 50,
    "decoder.onnx": b"dec",
    "tokens.txt": b"a 0\n",
}


def test_file_set_variant_downloads_each_pinned_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _cohere_variant(monkeypatch, _COHERE_FILES)
    requested = _serve_files(monkeypatch, _COHERE_FILES)

    target = ensure_model(model_dir, "cohere-nano-int8")

    assert target == model_dir / "fake-cohere"
    assert {p.name for p in target.iterdir()} == set(_COHERE_FILES)
    assert (target / "encoder.onnx.data").read_bytes() == b"E" * 50
    assert requested == [
        f"https://example.invalid/repo/resolve/abc/{name}" for name in _COHERE_FILES
    ]
    assert not list(model_dir.glob(".files-*"))


def test_file_set_hash_mismatch_installs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _cohere_variant(monkeypatch, _COHERE_FILES, bad="decoder.onnx")
    _serve_files(monkeypatch, _COHERE_FILES)

    with pytest.raises(ModelDownloadError, match="SHA-256.*decoder.onnx"):
        ensure_model(model_dir, "cohere-nano-int8")

    assert list(model_dir.iterdir()) == []


def test_file_set_with_a_path_in_a_name_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    payloads = {"../evil.txt": b"x", "tokens.txt": b"a 0\n"}
    _cohere_variant(monkeypatch, payloads)
    _serve_files(monkeypatch, payloads)

    with pytest.raises(ModelDownloadError, match="unsafe"):
        ensure_model(model_dir, "cohere-nano-int8")

    assert not (tmp_path / "evil.txt").exists()
    assert list(model_dir.iterdir()) == []


def test_cohere_variants_are_pinned_and_complete() -> None:
    for key in ("cohere-nano-int8",):
        spec = models.VARIANTS[key]
        assert spec.kind == "cohere"
        assert "/resolve/" in spec.files_url
        assert spec.files_url.rsplit("/", 1)[1] != "main"
        assert {f.name for f in spec.files} == {
            "encoder.onnx",
            "encoder.onnx.data",
            "decoder.onnx",
            "decoder.onnx.data",
            "tokens.txt",
            "LICENSE",
            "NOTICE.md",
        }
        assert all(len(f.sha256) == 64 for f in spec.files)
        assert spec.size_bytes == sum(f.size_bytes for f in spec.files)
        assert len(spec.languages) == 14 and spec.languages[0] == "en"
        assert spec.vendor == "Cohere Labs"
    assert models.model_display_name("cohere-nano-int8").endswith("int8")


class _FakeCohereRecognizer:
    """Records the per-stream language option, which is what sherpa-onnx reads."""

    def __init__(self) -> None:
        self.languages: list[str] = []
        self.decoded: list[int] = []

    def create_stream(self):
        from types import SimpleNamespace

        stream = SimpleNamespace(result=SimpleNamespace(text=" hi "))
        stream.set_option = lambda key, value: self.languages.append(f"{key}={value}")
        stream.accept_waveform = lambda rate, samples: self.decoded.append(len(samples))
        return stream

    def decode_stream(self, stream) -> None:
        pass


def test_cohere_sets_language_per_stream_and_splits_long_audio() -> None:
    import numpy as np

    fake = _FakeCohereRecognizer()
    transcriber = models.CohereTranscriber(fake, "cohere-nano-int8")
    short = np.ones(160, dtype=np.float32)

    assert transcriber.transcribe(short, 16000, "de-DE") == "hi"
    transcriber.transcribe(short, 16000, "ru")  # unsupported -> en
    transcriber.transcribe(short, 16000, None)
    assert fake.languages == ["language=de", "language=en", "language=en"]

    fake.decoded.clear()
    fake.languages.clear()
    long = np.ones(70 * 16000, dtype=np.float32)
    assert transcriber.transcribe(long, 16000, "fr") == "hi hi hi"
    assert fake.decoded == [30 * 16000, 30 * 16000, 10 * 16000]
    assert fake.languages == ["language=fr"] * 3


def test_cohere_empty_audio_and_bad_rate() -> None:
    import numpy as np

    fake = _FakeCohereRecognizer()
    transcriber = models.CohereTranscriber(fake, "cohere-nano-int8")

    assert transcriber.transcribe(np.zeros(0, dtype=np.float32), 0, "en") == ""
    with pytest.raises(ValueError, match="sample rate"):
        transcriber.transcribe(np.ones(10, dtype=np.float32), 0, "en")
    assert fake.decoded == []


def test_file_set_install_is_complete_or_redownloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    spec = _cohere_variant(monkeypatch, _COHERE_FILES)
    _serve_files(monkeypatch, _COHERE_FILES)
    target = ensure_model(model_dir, "cohere-nano-int8")

    # An older install without one of the files is not accepted as ready.
    (target / "encoder.onnx.data").unlink()
    assert not download._is_ready(target, spec)
    requested = _serve_files(monkeypatch, _COHERE_FILES)
    ensure_model(model_dir, "cohere-nano-int8")
    assert (target / "encoder.onnx.data").read_bytes() == b"E" * 50
    assert len(requested) == len(_COHERE_FILES)

    # A complete install is left alone.
    requested = _serve_files(monkeypatch, _COHERE_FILES)
    ensure_model(model_dir, "cohere-nano-int8")
    assert requested == []


def test_stale_staging_directories_are_pruned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / ".files-dead").mkdir()
    (model_dir / ".files-dead" / "x").write_bytes(b"x")
    (model_dir / ".download-dead.tar.bz2").write_bytes(b"x")
    (model_dir / ".vad-dead").write_bytes(b"x")
    (model_dir / ".speaker-dead").write_bytes(b"x")
    _cohere_variant(monkeypatch, _COHERE_FILES)
    _serve_files(monkeypatch, _COHERE_FILES)

    ensure_model(model_dir, "cohere-nano-int8")

    assert not [p for p in model_dir.iterdir() if p.name.startswith(".")]


@pytest.mark.parametrize("name", ["", ".", ".."])
def test_file_set_refuses_empty_and_dot_names(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    payloads = {name: b"x", "tokens.txt": b"a 0\n"}
    _cohere_variant(monkeypatch, payloads)
    _serve_files(monkeypatch, payloads)

    with pytest.raises(ModelDownloadError, match="unsafe"):
        ensure_model(model_dir, "cohere-nano-int8")


def test_cohere_clean_transcript_selects_itn(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []

    class _Rec:
        @staticmethod
        def from_cohere_transcribe(**kwargs):
            seen.append(kwargs)
            return _FakeCohereRecognizer()

    monkeypatch.setattr(models.sherpa_onnx, "OfflineRecognizer", _Rec)
    path = Path("/nonexistent")
    monkeypatch.setattr(Path, "is_file", lambda self: True)

    models.load_recognizer(path, "cohere-nano-int8", 2)
    models.load_recognizer(path, "cohere-nano-int8", 2, clean_transcript=False)

    assert [(k["use_punct"], k["use_itn"]) for k in seen] == [
        (True, True),
        (True, False),
    ]


def test_every_variant_names_a_licence_with_a_link() -> None:
    for spec in models.VARIANTS.values():
        assert spec.license and spec.license_url.startswith("https://"), spec.key
    cohere = models.get_variant("cohere-nano-int8")
    assert cohere.license == "Apache-2.0"
    assert cohere.license_url.endswith("/LICENSE")
    assert cohere.notice_url.endswith("/NOTICE.md")
    pinned = cohere.files_url.split("/resolve/")[1]
    assert cohere.license_url.split("/blob/")[1].startswith(pinned + "/")
    assert cohere.notice_url.split("/blob/")[1].startswith(pinned + "/")


def test_configuration_screen_links_every_licence() -> None:
    import yaml

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text())
    for lang in ("en", "de"):
        text = yaml.safe_load((root / "translations" / f"{lang}.yaml").read_text())
        options = text["configuration"]
        assert set(options) == set(config["options"]), lang
        assert all(o.get("name") for o in options.values()), lang
        description = options["variant"]["description"]
        for spec in models.VARIANTS.values():
            assert spec.license_url in description, (lang, spec.key)
            if spec.notice_url:
                assert spec.notice_url in description, (lang, spec.key)


def test_licence_is_logged_when_a_download_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import dataclasses

    spec = dataclasses.replace(
        _cohere_variant(monkeypatch, _COHERE_FILES),
        license_url="https://example.invalid/LICENSE",
        notice_url="https://example.invalid/NOTICE.md",
    )
    monkeypatch.setitem(models.VARIANTS, "cohere-nano-int8", spec)
    _serve_files(monkeypatch, _COHERE_FILES)
    with caplog.at_level("INFO"):
        ensure_model(tmp_path, "cohere-nano-int8")
    assert "https://example.invalid/LICENSE" in caplog.text
    assert "https://example.invalid/NOTICE.md" in caplog.text

    caplog.clear()
    with caplog.at_level("INFO"):
        ensure_model(tmp_path, "cohere-nano-int8")  # already installed
    assert "model licence" not in caplog.text


def test_clean_transcript_flag_parses() -> None:
    from wyoming_parakeet.__main__ import build_parser

    def parse(*flags: str):
        return build_parser().parse_args(["--model-dir", "/tmp/m", *flags])

    assert parse().clean_transcript is True
    assert parse("--no-clean-transcript").clean_transcript is False
    assert parse("--clean-transcript").clean_transcript is True
