"""TinyASR wrapper: fake C library, ownership, joining, NaN, pack routing."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from wyoming_parakeet import models
from wyoming_parakeet.tinyasr import (
    DEFAULT_PACK,
    MIN_SAMPLES,
    TinyAsrError,
    TinyAsrTranscriber,
    _join_words,
    load_library,
)

MODEL_DIR = Path("/models/tinyasr")


class FakeLibrary:
    """In-memory stand-in for the ctypes binding."""

    def __init__(self) -> None:
        self.loaded: list[tuple[str, str]] = []
        self.threads: list[tuple[object, int]] = []
        self.freed_models: list[object] = []
        self.files: list[object] = []
        self.freed_files: list[object] = []
        self.pushes: list[np.ndarray] = []
        self.file_new_calls: list[tuple[object, str, int]] = []
        self.next_strings: list[str] = []
        self.fail_load: set[str] = set()
        self.fail_set_threads = False
        self.fail_file_new = False
        self.fail_push = False
        self.fail_next = False
        self._counter = 0

    def _handle(self, kind: str) -> object:
        self._counter += 1
        return f"{kind}-{self._counter}"

    def load_file(self, asr_path, vad_path):
        name = Path(asr_path).name
        self.loaded.append((name, Path(vad_path).name))
        if name in self.fail_load:
            raise TinyAsrError(f"cannot load {name}: broken")
        return self._handle("model")

    def set_threads(self, models, threads):
        self.threads.append((models, threads))
        if self.fail_set_threads:
            raise TinyAsrError("set_threads failed")

    def free_models(self, models):
        self.freed_models.append(models)

    def file_new(self, models, language, beam=0):
        self.file_new_calls.append((models, language, beam))
        if self.fail_file_new:
            raise TinyAsrError("file_new failed")
        file = self._handle("file")
        self.files.append(file)
        return file

    def file_push(self, file, samples):
        self.pushes.append(np.array(samples, dtype=np.float32, copy=True))
        if self.fail_push:
            raise TinyAsrError("push failed")

    def file_finish(self, file):
        pass

    def file_next(self, file):
        if self.fail_next:
            raise TinyAsrError("next failed")
        return self.next_strings.pop(0) if self.next_strings else None

    def file_free(self, file):
        self.freed_files.append(file)


@pytest.fixture
def fake() -> FakeLibrary:
    return FakeLibrary()


def _make(fake: FakeLibrary, num_threads: int = 4) -> TinyAsrTranscriber:
    return TinyAsrTranscriber(
        MODEL_DIR, "tinyasr", num_threads=num_threads, library=fake
    )


def _audio(seconds: float = 0.5, rate: int = 16000) -> np.ndarray:
    return np.zeros(int(seconds * rate), dtype=np.float32)


def test_startup_loads_english_pack_and_sets_threads(fake: FakeLibrary) -> None:
    transcriber = _make(fake, num_threads=3)
    assert fake.loaded == [(f"{DEFAULT_PACK}.tzf", "silero_vad.onnx")]
    assert fake.threads == [("model-1", 3)]
    assert transcriber.loaded_packs == (DEFAULT_PACK,)
    transcriber.close()
    assert fake.freed_models == ["model-1"]


def test_join_flag_with_space_between_other_words(fake: FakeLibrary) -> None:
    fake.next_strings = [
        json.dumps(
            [
                {"text": "你", "start": 0.0, "end": 0.2},
                {"text": "好", "start": 0.2, "end": 0.4, "join": True},
            ]
        ),
        json.dumps([{"text": "welt", "start": 0.5, "end": 0.9}]),
    ]
    transcriber = _make(fake)
    assert transcriber.transcribe(_audio(), 16000, "en") == "你好 welt"
    assert fake.freed_files == fake.files


def test_join_words_helper_edge_cases() -> None:
    assert _join_words([]) == ""
    assert _join_words([{"text": "a"}, {"text": "b", "join": True}]) == "ab"
    assert _join_words([{"text": "a"}, {"text": "b"}]) == "a b"
    assert _join_words([{"text": ""}, {"text": "b"}]) == "b"


def test_nan_inf_and_out_of_range_audio_is_cleaned(fake: FakeLibrary) -> None:
    fake.next_strings = ['[{"text":"ok"}]']
    transcriber = _make(fake)
    audio = np.array(
        [np.nan, np.inf, -np.inf, 2.0, -2.0, 0.25, -0.5] * 100, dtype=np.float32
    )
    assert transcriber.transcribe(audio, 16000, "en") == "ok"
    pushed = fake.pushes[0]
    assert pushed.shape == audio.shape
    assert np.isfinite(pushed).all()
    assert float(pushed.min()) >= -1.0
    assert float(pushed.max()) <= 1.0
    assert pushed[0] == 0.0 and pushed[1] == 0.0 and pushed[2] == 0.0
    assert pushed[3] == 1.0 and pushed[4] == -1.0


def test_short_audio_returns_empty_without_calling_library(fake: FakeLibrary) -> None:
    transcriber = _make(fake)
    assert transcriber.transcribe(_audio(MIN_SAMPLES / 16000 - 0.001), 16000) == ""
    assert transcriber.transcribe(np.zeros(0, np.float32), 16000) == ""
    assert fake.file_new_calls == []
    assert fake.pushes == []
    # 20 ms exactly is accepted.
    fake.next_strings = ['[{"text":"hi"}]']
    assert transcriber.transcribe(_audio(MIN_SAMPLES / 16000), 16000) == "hi"
    assert len(fake.file_new_calls) == 1


def test_resamples_to_16k(fake: FakeLibrary) -> None:
    fake.next_strings = ['[{"text":"hi"}]']
    transcriber = _make(fake)
    assert transcriber.transcribe(_audio(0.5, rate=8000), 8000, "en") == "hi"
    assert fake.pushes[0].size == 8000


def test_language_to_pack_routing_and_lazy_load(fake: FakeLibrary) -> None:
    fake.next_strings = ['[{"text":"a"}]'] * 4
    transcriber = _make(fake)
    assert fake.loaded == [(f"{DEFAULT_PACK}.tzf", "silero_vad.onnx")]

    # German regional code maps to fr-de, loaded once and kept.
    transcriber.transcribe(_audio(), 16000, "de-DE")
    assert fake.loaded[-1] == ("fr-de.tzf", "silero_vad.onnx")
    assert len(fake.loaded) == 2
    transcriber.transcribe(_audio(), 16000, "de")
    assert len(fake.loaded) == 2

    # Spanish maps to en-es-it-pt; Italian reuses it.
    transcriber.transcribe(_audio(), 16000, "es_ES")
    assert fake.loaded[-1] == ("en-es-it-pt.tzf", "silero_vad.onnx")
    transcriber.transcribe(_audio(), 16000, "it")
    assert len(fake.loaded) == 3

    languages = [call[1] for call in fake.file_new_calls]
    assert languages == ["de", "de", "es", "it"]

    # Unsupported language falls back to English and the already-loaded pack.
    fake.next_strings = ['[{"text":"b"}]']
    transcriber.transcribe(_audio(), 16000, "ja")
    assert fake.file_new_calls[-1][1] == "en"
    assert len(fake.loaded) == 3
    # Every file object was freed in finally.
    assert sorted(map(str, fake.freed_files)) == sorted(map(str, fake.files))


def test_failed_lazy_load_logs_error_and_returns_empty(
    fake: FakeLibrary, caplog
) -> None:
    fake.fail_load.add("fr-de.tzf")
    transcriber = _make(fake)
    with caplog.at_level(logging.ERROR):
        assert transcriber.transcribe(_audio(), 16000, "de") == ""
    assert "fr-de" in caplog.text
    assert "could not load language pack" in caplog.text
    # The service still answers in English.
    fake.next_strings = ['[{"text":"still alive"}]']
    assert transcriber.transcribe(_audio(), 16000, "en") == "still alive"


def test_set_threads_failure_frees_model_handle(fake: FakeLibrary) -> None:
    fake.fail_set_threads = True
    with pytest.raises(TinyAsrError, match="set_threads"):
        _make(fake)
    assert fake.freed_models == ["model-1"]


def test_file_is_freed_on_push_error(fake: FakeLibrary) -> None:
    fake.fail_push = True
    transcriber = _make(fake)
    with pytest.raises(TinyAsrError, match="push"):
        transcriber.transcribe(_audio(), 16000, "en")
    assert fake.files == ["file-2"]
    assert fake.freed_files == ["file-2"]


def test_file_is_freed_on_next_error(fake: FakeLibrary) -> None:
    fake.fail_next = True
    transcriber = _make(fake)
    with pytest.raises(TinyAsrError, match="next"):
        transcriber.transcribe(_audio(), 16000, "en")
    assert fake.freed_files == fake.files


def test_file_new_failure_frees_nothing_and_keeps_models(fake: FakeLibrary) -> None:
    fake.fail_file_new = True
    transcriber = _make(fake)
    with pytest.raises(TinyAsrError, match="file_new"):
        transcriber.transcribe(_audio(), 16000, "en")
    assert fake.files == [] and fake.freed_files == []
    assert fake.freed_models == []


def test_close_frees_all_loaded_models_once(fake: FakeLibrary) -> None:
    transcriber = _make(fake)
    fake.next_strings = ['[{"text":"x"}]']
    transcriber.transcribe(_audio(), 16000, "fr")
    assert len(fake.loaded) == 2
    transcriber.close()
    assert sorted(map(str, fake.freed_models)) == sorted(["model-1", "model-2"])
    transcriber.close()
    assert len(fake.freed_models) == 2
    with pytest.raises(RuntimeError, match="closed"):
        transcriber.transcribe(_audio(), 16000, "en")


def test_missing_library_names_variant(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("WYOMING_PARAKEET_TINYASR_LIB", str(tmp_path / "missing.so"))
    with pytest.raises(TinyAsrError, match="variant tinyasr"):
        load_library("tinyasr")


def test_other_variants_never_load_the_tinyasr_library(monkeypatch, tmp_path) -> None:
    # resolve_language and model metadata work without any libtinyasr.so.
    assert models.resolve_language("tinyasr", "de-DE") == "de"
    assert models.resolve_language("tinyasr", "ja") == "en"
    assert models.VARIANTS["tinyasr"].kind == "tinyasr"
    monkeypatch.setenv("WYOMING_PARAKEET_TINYASR_LIB", str(tmp_path / "missing.so"))
    assert models.resolve_language("tdt-int8", "en") == "en"
