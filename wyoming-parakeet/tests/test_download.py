"""Download/verify/extract units. No network, no real model files."""

from __future__ import annotations

import gzip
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
        "cohere-nano-q4km",
        "cohere-nano-q4ks",
        "cohere-nano-q3km",
        "cohere-nano-q3ks",
        "cohere-nano-q2k",
        "cohere-2b-q4km",
        "tinyasr",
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


def test_gz_file_set_installs_only_unpacked_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = b"hello world " * 1000
    packed = gzip.compress(raw)
    files = {
        "en-ru-uk.tzf": (raw, packed),
        "silero_vad.onnx": (b"vad", gzip.compress(b"vad")),
    }
    items = tuple(
        models.ModelFile(
            name,
            hashlib.sha256(gz).hexdigest(),
            len(data),
            gz_size_bytes=len(gz),
        )
        for name, (data, gz) in files.items()
    )
    spec = models.Variant(
        key="tinyasr",
        size_bytes=sum(item.gz_size_bytes for item in items),
        kind="tinyasr",
        directory="fake-tiny",
        files_url="https://example.invalid/TinyASR/resolve/abc/models",
        files=items,
    )
    monkeypatch.setitem(models.VARIANTS, "tinyasr", spec)
    payloads = {name + ".gz": gz for name, (_data, gz) in files.items()}
    requested = _serve_files(monkeypatch, payloads)
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    target = ensure_model(model_dir, "tinyasr")

    assert target == model_dir / "fake-tiny"
    assert {p.name for p in target.iterdir()} == set(files)
    assert (target / "en-ru-uk.tzf").read_bytes() == raw
    assert (target / "silero_vad.onnx").read_bytes() == b"vad"
    assert all(url.endswith(".gz") for url in requested)
    assert not list(model_dir.glob(".files-*"))

    # Ready by unpacked name and size: a restart does not download again.
    monkeypatch.setattr(
        download.urllib.request,
        "urlopen",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")),
    )
    assert ensure_model(model_dir, "tinyasr") == target


def test_gz_file_set_wrong_hash_installs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = b"some text" * 100
    packed = gzip.compress(raw)
    item = models.ModelFile(
        "en-ru-uk.tzf", "0" * 64, len(raw), gz_size_bytes=len(packed)
    )
    spec = models.Variant(
        key="tinyasr",
        size_bytes=len(packed),
        kind="tinyasr",
        directory="fake-tiny",
        files_url="https://example.invalid/models",
        files=(item,),
    )
    monkeypatch.setitem(models.VARIANTS, "tinyasr", spec)
    _serve_files(monkeypatch, {"en-ru-uk.tzf.gz": packed})
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    with pytest.raises(ModelDownloadError, match="SHA-256.*en-ru-uk.tzf.gz"):
        ensure_model(model_dir, "tinyasr")

    assert list(model_dir.iterdir()) == []


def test_gz_file_set_oversized_unpack_is_rejected_and_cleaned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packed = gzip.compress(b"x" * 5000)
    item = models.ModelFile(
        "en-ru-uk.tzf",
        hashlib.sha256(packed).hexdigest(),
        100,  # declared unpacked size, far below the real 5000 bytes
        gz_size_bytes=len(packed),
    )
    spec = models.Variant(
        key="tinyasr",
        size_bytes=len(packed),
        kind="tinyasr",
        directory="fake-tiny",
        files_url="https://example.invalid/models",
        files=(item,),
    )
    monkeypatch.setitem(models.VARIANTS, "tinyasr", spec)
    _serve_files(monkeypatch, {"en-ru-uk.tzf.gz": packed})
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    with pytest.raises(ModelDownloadError, match="exceeds the expected"):
        ensure_model(model_dir, "tinyasr")

    assert list(model_dir.iterdir()) == []
    assert not (model_dir / "fake-tiny").exists()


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


def test_cohere_2b_and_tinyasr_metadata() -> None:
    two_b = models.VARIANTS["cohere-2b-q4km"]
    nano = models.VARIANTS["cohere-nano-q4km"]
    assert two_b.kind == "cohere-gguf"
    assert two_b.languages == nano.languages
    assert two_b.license == "Apache-2.0"
    assert two_b.model_url == "https://huggingface.co/CohereLabs/cohere-transcribe-2.0"
    assert two_b.files_url == (
        "https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf"
        "/resolve/c5ee570b152bafdede71a08da15a10526d889209"
    )
    assert len(two_b.files) == 1
    item = two_b.files[0]
    assert item.name == "cohere-transcribe-2.0-Q4_K_M.gguf"
    assert item.size_bytes == 1_404_711_296 == two_b.size_bytes
    assert item.sha256 == (
        "27ce7f9d9a69bf00353e8d69a17a4a79f070fad993a3e836ab76514589da8890"
    )
    assert two_b.directory == "cohere-transcribe-2.0-2b-q4km"

    tiny = models.VARIANTS["tinyasr"]
    assert tiny.kind == "tinyasr"
    assert tiny.languages == ("en", "de", "fr", "es", "it", "pt", "ru", "uk")
    assert tiny.license == "Apache-2.0"
    assert tiny.model_url == "https://huggingface.co/TelegramMessenger/TinyASR"
    assert tiny.files_url.endswith(
        "/TelegramMessenger/TinyASR/resolve/"
        "688bb321efd4609a4ff1378647faba0a6ce4e48e/models"
    )
    files = {f.name: f for f in tiny.files}
    assert set(files) == {
        "en-ru-uk.tzf",
        "fr-de.tzf",
        "en-es-it-pt.tzf",
        "silero_vad.onnx",
    }
    assert files["en-ru-uk.tzf"].size_bytes == 38_257_705
    assert files["en-ru-uk.tzf"].gz_size_bytes == 33_400_935
    assert files["fr-de.tzf"].size_bytes == 37_013_290
    assert files["fr-de.tzf"].gz_size_bytes == 32_274_593
    assert files["en-es-it-pt.tzf"].size_bytes == 36_923_569
    assert files["en-es-it-pt.tzf"].gz_size_bytes == 32_201_841
    assert files["silero_vad.onnx"].size_bytes == 2_204_103
    assert files["silero_vad.onnx"].gz_size_bytes == 1_936_861
    assert all(f.download_name.endswith(".gz") for f in files.values())
    assert tiny.size_bytes == sum(f.gz_size_bytes for f in files.values())


def test_configuration_screen_links_every_licence() -> None:
    import yaml

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text())
    for lang in ("en", "de"):
        text = yaml.safe_load((root / "translations" / f"{lang}.yaml").read_text())
        options = text["configuration"]
        schema_keys = {key.rstrip("?") for key in config["schema"]}
        assert set(options) == schema_keys, lang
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


# ------------------------------------------------------------------ GGUF models


def test_cohere_gguf_variants_are_pinned_and_complete() -> None:
    expected = {
        "cohere-nano-q4km": (
            "cohere-transcribe-2.0-nano-Q4_K_M.gguf",
            334_728_224,
            "96685bb54510d43e6cd7c729d02931a232466721cc4de3cec5d5d4f3438bcf81",
            "https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf"
            "/resolve/e964315c3683c5c767418452ccce0819f455ac11",
        ),
        "cohere-nano-q4ks": (
            "cohere-transcribe-2.0-nano-CQ-Q4_K_S.gguf",
            306_941_152,
            "313e318518b87aedc84b333bf2ef326ca36b6e8e4a86faf4ca325070dcaf2ad7",
            "https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF"
            "/resolve/d2566ed5d4be81ac640858cef226563ffde21699",
        ),
        "cohere-nano-q3km": (
            "cohere-transcribe-2.0-nano-CQ-Q3_K_M.gguf",
            279_326_944,
            "dec5c6e6d44b960278f8b23dd3bcf5c06e6dff47c14401f09bcd1ac496f0b861",
            "https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF"
            "/resolve/d2566ed5d4be81ac640858cef226563ffde21699",
        ),
        "cohere-nano-q3ks": (
            "cohere-transcribe-2.0-nano-CQ-Q3_K_S.gguf",
            251_705_568,
            "c3d188669ba08e9f854baca96e6bcae585f9ae9a21e46c25ce2e06571e6eba35",
            "https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF"
            "/resolve/d2566ed5d4be81ac640858cef226563ffde21699",
        ),
        "cohere-nano-q2k": (
            "cohere-transcribe-2.0-nano-CQ-Q2_K.gguf",
            224_096_992,
            "0d8c46b05e0321e10c8805abc53010803f37bf75dba1dfd19db16dc98157dd36",
            "https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF"
            "/resolve/d2566ed5d4be81ac640858cef226563ffde21699",
        ),
    }
    int8 = models.VARIANTS["cohere-nano-int8"]
    for key, (filename, size, sha256, files_url) in expected.items():
        spec = models.VARIANTS[key]
        assert spec.kind == "cohere-gguf"
        assert spec.directory == f"cohere-transcribe-2.0-nano-{key.rsplit('-', 1)[1]}"
        assert spec.files_url == files_url
        assert spec.files_url.rsplit("/", 1)[1] != "main"
        assert len(spec.files) == 1
        item = spec.files[0]
        assert item.name == filename
        assert item.size_bytes == size
        assert item.sha256 == sha256
        assert spec.size_bytes == size
        assert spec.languages == int8.languages
        assert len(spec.languages) == 14
        assert spec.model_name == "cohere-transcribe-2.0-nano"
        assert spec.vendor == "Cohere Labs"
        assert spec.model_version == f"2.0-{key.rsplit('-', 1)[1]}"
        assert spec.display_name == spec.directory
        assert spec.license == "Apache-2.0"
        pinned = spec.files_url.split("/resolve/")[1]
        assert spec.license_url.startswith(spec.files_url.split("/resolve/")[0])
        assert spec.license_url.split("/blob/")[1].startswith(pinned + "/")
        assert spec.notice_url == ""


def _gguf_variant(
    monkeypatch: pytest.MonkeyPatch,
    payloads: dict[str, bytes],
    *,
    key: str = "cohere-nano-q4km",
) -> models.Variant:
    files = tuple(
        models.ModelFile(name, hashlib.sha256(data).hexdigest(), len(data))
        for name, data in payloads.items()
    )
    spec = models.Variant(
        key=key,
        size_bytes=sum(f.size_bytes for f in files),
        kind="cohere-gguf",
        directory="fake-gguf",
        files_url="https://example.invalid/repo/resolve/abc",
        files=files,
        languages=models._COHERE_LANGUAGES,
    )
    monkeypatch.setitem(models.VARIANTS, key, spec)
    return spec


def test_gguf_file_set_is_ready_without_tokens_txt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _gguf_variant(monkeypatch, {"model.gguf": b"GGUF" * 4})
    target = tmp_path / spec.directory
    target.mkdir()
    assert not download._is_ready(target, spec)

    (target / "model.gguf").write_bytes(b"GGUF")  # wrong size
    assert not download._is_ready(target, spec)

    (target / "model.gguf").write_bytes(b"GGUF" * 4)
    assert not (target / "tokens.txt").exists()
    assert download._is_ready(target, spec)


def test_archive_variant_still_needs_tokens_txt(tmp_path: Path) -> None:
    target = tmp_path / "archive"
    target.mkdir()
    (target / "encoder.int8.onnx").write_bytes(b"\x00" * 8)
    assert not download._is_ready(target, models.VARIANTS["tdt-int8"])
    (target / "tokens.txt").write_text("a 0\n")
    assert download._is_ready(target, models.VARIANTS["tdt-int8"])


def test_gguf_file_set_downloads_and_stays_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    payloads = {"model.gguf": b"GGUF" * 4}
    _gguf_variant(monkeypatch, payloads)
    requested = _serve_files(monkeypatch, payloads)

    target = ensure_model(model_dir, "cohere-nano-q4km")
    assert target == model_dir / "fake-gguf"
    assert (target / "model.gguf").read_bytes() == b"GGUF" * 4
    assert not (target / "tokens.txt").exists()
    assert requested == ["https://example.invalid/repo/resolve/abc/model.gguf"]

    requested = _serve_files(monkeypatch, payloads)
    ensure_model(model_dir, "cohere-nano-q4km")
    assert requested == []


def _fake_transcribe_cpp(monkeypatch: pytest.MonkeyPatch, calls: list[dict]):
    """Install a stand-in ``transcribe_cpp`` module; record model and run calls."""
    import sys
    from types import ModuleType, SimpleNamespace

    fake = ModuleType("transcribe_cpp")
    errors = ModuleType("transcribe_cpp.errors")

    class OutputTruncated(Exception):
        def __init__(self, partial_result=None) -> None:
            super().__init__("output truncated")
            self.partial_result = partial_result

    class Session:
        def __init__(self, model, n_threads: int) -> None:
            self.model = model
            self.n_threads = n_threads
            calls.append({"n_threads": n_threads})

        def run(self, pcm, **kwargs):
            calls.append({"pcm": pcm, "kwargs": kwargs})
            outcome = fake.next_result
            fake.next_result = None
            if isinstance(outcome, BaseException):
                raise outcome
            return SimpleNamespace(text="hello" if outcome is None else outcome)

    class Model:
        def __init__(self, path: str, backend: str = "auto") -> None:
            calls.append({"model_path": path, "backend": backend})

        def session(self, n_threads: int = 4) -> Session:
            return Session(self, n_threads)

    errors.OutputTruncated = OutputTruncated
    fake.errors = errors
    fake.Model = Model
    fake.next_result = None
    fake.callback = None
    fake.set_log_callback = lambda handler: setattr(fake, "callback", handler)
    monkeypatch.setitem(sys.modules, "transcribe_cpp", fake)
    monkeypatch.setitem(sys.modules, "transcribe_cpp.errors", errors)
    return fake


def _load_gguf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    key: str = "cohere-nano-q4km",
    words=None,
    clean_transcript: bool = True,
):
    import os

    monkeypatch.delenv("TRANSCRIBE_BACKENDS", raising=False)
    spec = _gguf_variant(monkeypatch, {"cohere.gguf": b"GGUF"}, key=key)
    directory = tmp_path / spec.directory
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cohere.gguf").write_bytes(b"GGUF")
    calls: list[dict] = []
    fake = _fake_transcribe_cpp(monkeypatch, calls)
    transcriber = models.load_recognizer(
        directory, key, 2, clean_transcript=clean_transcript, words=words
    )
    assert os.environ["TRANSCRIBE_BACKENDS"] == "cpu"
    return transcriber, fake, calls


def test_gguf_loads_one_cpu_session_and_registers_log_callback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transcriber, fake, calls = _load_gguf(monkeypatch, tmp_path)

    assert isinstance(transcriber, models.GgufTranscriber)
    assert transcriber.variant == "cohere-nano-q4km"
    assert calls[0]["backend"] == "cpu"
    assert calls[0]["model_path"].endswith("cohere.gguf")
    assert calls[1] == {"n_threads": 2}
    assert fake.callback is models._native_log

    # The same session (no new model or session) serves every decode.
    import numpy as np

    transcriber.transcribe(np.ones(800, dtype=np.float32), 16000, "de")
    transcriber.transcribe(np.ones(800, dtype=np.float32), 16000, "de")
    assert sum("model_path" in call for call in calls) == 1
    assert sum("n_threads" in call for call in calls) == 1


def test_gguf_maps_language_and_transcript_style(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import numpy as np

    transcriber, fake, calls = _load_gguf(monkeypatch, tmp_path)
    audio = np.ones(800, dtype=np.float32)

    assert transcriber.transcribe(audio, 16000, "de-DE") == "hello"
    transcriber.transcribe(audio, 16000, "ru")  # unsupported -> en
    transcriber.transcribe(audio, 16000, None)
    runs = [call["kwargs"] for call in calls if "kwargs" in call]
    assert [(r["language"], r["transcript_style"], r["timestamps"]) for r in runs] == [
        ("de", "clean", "none"),
        ("en", "clean", "none"),
        ("en", "clean", "none"),
    ]

    verbatim, _, verbatim_calls = _load_gguf(
        monkeypatch, tmp_path / "verbatim", clean_transcript=False
    )
    verbatim.transcribe(audio, 16000, "en")
    assert verbatim_calls[-1]["kwargs"]["transcript_style"] == "verbatim"

    assert transcriber.transcribe(audio, 16000, "en") == "hello"  # still clean
    assert calls[-1]["kwargs"]["transcript_style"] == "clean"


def test_gguf_truncated_output_uses_partial_text(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from types import SimpleNamespace

    import numpy as np

    transcriber, fake, calls = _load_gguf(monkeypatch, tmp_path)
    audio = np.ones(800, dtype=np.float32)

    fake.next_result = fake.errors.OutputTruncated(SimpleNamespace(text=" bis hier "))
    with caplog.at_level("WARNING"):
        assert transcriber.transcribe(audio, 16000, "de") == "bis hier"
    assert "truncated" in caplog.text

    fake.next_result = fake.errors.OutputTruncated(None)
    assert transcriber.transcribe(audio, 16000, "de") == ""

    # Other errors are not swallowed.
    fake.next_result = RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        transcriber.transcribe(audio, 16000, "de")


@pytest.mark.parametrize("count", [0, 100, 319])
def test_gguf_short_audio_returns_empty_without_decoding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, count: int
) -> None:
    import numpy as np

    transcriber, fake, calls = _load_gguf(monkeypatch, tmp_path)
    assert transcriber.transcribe(np.ones(count, dtype=np.float32), 16000, "en") == ""
    assert not [call for call in calls if "pcm" in call]


def test_gguf_bad_rate_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import numpy as np

    transcriber, fake, calls = _load_gguf(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="sample rate"):
        transcriber.transcribe(np.ones(800, dtype=np.float32), 0, "en")
    with pytest.raises(ValueError, match="sample rate"):
        transcriber.transcribe(np.ones(0, dtype=np.float32), -1, "en")
    assert not [call for call in calls if "pcm" in call]


def test_gguf_resamples_to_16k_before_decoding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import numpy as np

    transcriber, fake, calls = _load_gguf(monkeypatch, tmp_path)
    assert (
        transcriber.transcribe(np.ones(4800, dtype=np.float32), 48000, "en") == "hello"
    )
    pcm = calls[-1]["pcm"]
    assert pcm.dtype == np.float32 and pcm.flags["C_CONTIGUOUS"]
    assert pcm.shape == (1600,)

    # 16 kHz audio is passed through untouched.
    assert (
        transcriber.transcribe(np.ones(800, dtype=np.float32), 16000, "en") == "hello"
    )
    assert calls[-1]["pcm"].shape == (800,)

    # Just under 20 ms at 48 kHz rounds to 320 samples or fewer: no decode.
    before = len(calls)
    assert transcriber.transcribe(np.ones(959, dtype=np.float32), 48000, "en") == ""
    assert len(calls) == before


def test_gguf_uses_spelling_fixes_but_no_booster(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import numpy as np

    from wyoming_parakeet.words import WordStore

    store = WordStore(tmp_path / "words.json")
    store.save(
        presets=(),
        strength="normal",
        words="Tea = tee\nPhilips Hue = phillips hue",
    )
    store.set_booster(object())
    transcriber, fake, calls = _load_gguf(monkeypatch, tmp_path, words=store)

    assert store.booster is None
    assert transcriber.word_state
    fake.next_result = "phillips hue"
    assert (
        transcriber.transcribe(np.ones(800, dtype=np.float32), 16000, "en")
        == "Philips Hue"
    )


def test_gguf_routes_native_log_levels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    transcriber, fake, calls = _load_gguf(monkeypatch, tmp_path)
    callback = fake.callback
    with caplog.at_level(logging.DEBUG, logger="wyoming_parakeet.models"):
        callback(1, "info line")
        callback(2, "warn line")
        callback(3, "error line")
        callback(4, "debug line")
        callback(4, "")
    records = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert ("DEBUG", "transcribe.cpp: info line") in records
    assert ("WARNING", "transcribe.cpp: warn line") in records
    assert ("WARNING", "transcribe.cpp: error line") in records
    assert ("DEBUG", "transcribe.cpp: debug line") in records
    assert len(records) == 4


def test_gguf_missing_library_names_the_variant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys

    spec = _gguf_variant(monkeypatch, {"cohere.gguf": b"GGUF"})
    directory = tmp_path / spec.directory
    directory.mkdir()
    (directory / "cohere.gguf").write_bytes(b"GGUF")
    monkeypatch.setitem(sys.modules, "transcribe_cpp", None)

    with pytest.raises(RuntimeError, match="cohere-nano-q4km.*transcribe-cpp"):
        models.load_recognizer(directory, "cohere-nano-q4km", 2)


@pytest.mark.parametrize(
    "key", ["cohere-nano-q3km", "cohere-nano-q3ks", "cohere-nano-q2k"]
)
def test_gguf_small_quant_load_failure_points_at_the_patched_library(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str
) -> None:
    spec = _gguf_variant(monkeypatch, {"cohere.gguf": b"GGUF"}, key=key)
    directory = tmp_path / spec.directory
    directory.mkdir()
    (directory / "cohere.gguf").write_bytes(b"GGUF")
    calls: list[dict] = []
    fake = _fake_transcribe_cpp(monkeypatch, calls)

    class FailingModel:
        def __init__(self, path: str, backend: str = "auto") -> None:
            raise RuntimeError("unsupported quantisation type")

    fake.Model = FailingModel
    with pytest.raises(RuntimeError, match=f"{key}.*native/transcribe-cpp") as caught:
        models.load_recognizer(directory, key, 2)
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_other_models_never_import_transcribe_cpp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    class _Rec:
        @staticmethod
        def from_cohere_transcribe(**kwargs):
            return _FakeCohereRecognizer()

    monkeypatch.setitem(sys.modules, "transcribe_cpp", None)
    monkeypatch.setattr(models.sherpa_onnx, "OfflineRecognizer", _Rec)
    monkeypatch.setattr(Path, "is_file", lambda self: True)

    transcriber = models.load_recognizer(Path("/nonexistent"), "cohere-nano-int8", 2)
    assert isinstance(transcriber, models.CohereTranscriber)
    assert not hasattr(transcriber, "_model")
    assert sys.modules["transcribe_cpp"] is None
