"""Recognizer wiring for word lists: hotwords, filtering and fixes.

No real model and no network; sherpa is replaced by tiny fake recognizers.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wyoming_parakeet import models
from wyoming_parakeet import words as words_module
from wyoming_parakeet.words import WordStore

TOKENS = [
    "<unk> 0",
    "▁T 1",
    "▁e 2",
    "▁a 3",
    "▁P 4",
    "▁h 5",
    "▁i 6",
    "▁l 7",
    "▁p 8",
    "▁s 9",
    "▁H 10",
    "▁u 11",
]


class _Stream:
    def __init__(self, hotwords: str | None = None) -> None:
        self.hotwords = hotwords
        self.result = SimpleNamespace(text="")
        self.options: dict[str, str] = {}
        self.decoded = False
        self.chunks: list[tuple[int, np.ndarray]] = []

    def accept_waveform(self, rate: int, samples: np.ndarray) -> None:
        self.chunks.append((rate, samples))

    def input_finished(self) -> None:
        pass

    def set_option(self, key: str, value: str) -> None:
        self.options[key] = value


class _Offline:
    created: list[dict] = []
    streams: list[_Stream] = []
    text = ""

    def __init__(self) -> None:
        canary = SimpleNamespace(src_lang="en", tgt_lang="en")
        self.config = SimpleNamespace(model_config=SimpleNamespace(canary=canary))
        self.recognizer = SimpleNamespace(set_config=lambda config: None)

    @classmethod
    def from_transducer(cls, **kwargs):
        cls.created.append(kwargs)
        return cls()

    @classmethod
    def from_nemo_ctc(cls, **kwargs):
        cls.created.append(kwargs)
        return cls()

    @classmethod
    def from_nemo_canary(cls, **kwargs):
        cls.created.append(kwargs)
        return cls()

    @classmethod
    def from_cohere_transcribe(cls, **kwargs):
        cls.created.append(kwargs)
        return cls()

    def create_stream(self, *args):
        stream = _Stream(args[0] if args else None)
        type(self).streams.append(stream)
        return stream

    def decode_stream(self, stream: _Stream) -> None:
        stream.result = SimpleNamespace(text=type(self).text)


class _Online:
    created: list[dict] = []
    streams: list[_Stream] = []
    text = ""

    @classmethod
    def from_transducer(cls, **kwargs):
        cls.created.append(kwargs)
        return cls()

    def create_stream(self, *args):
        stream = _Stream(args[0] if args else None)
        type(self).streams.append(stream)
        return stream

    def is_ready(self, stream: _Stream) -> bool:
        return not stream.decoded

    def decode_stream(self, stream: _Stream) -> None:
        stream.decoded = True
        stream.result = SimpleNamespace(text=type(self).text)

    def get_result(self, stream: _Stream) -> str:
        return type(self).text


def _write_tokens(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _model_dir(tmp_path: Path, lines: list[str]) -> Path:
    model = tmp_path / "model"
    model.mkdir()
    _write_tokens(model / "tokens.txt", lines)
    for name in (
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "joiner.int8.onnx",
        "model.int8.onnx",
    ):
        (model / name).write_bytes(b"x")
    return model


def test_load_recognizer_without_words_stays_greedy(tmp_path, monkeypatch) -> None:
    path = _model_dir(tmp_path, TOKENS)
    monkeypatch.setattr(models.sherpa_onnx, "OfflineRecognizer", _Offline)
    _Offline.created.clear()

    models.load_recognizer(path, "tdt-int8", 2)

    kwargs = _Offline.created[-1]
    assert kwargs["decoding_method"] == "greedy_search"
    assert "bpe_vocab" not in kwargs
    assert "modeling_unit" not in kwargs
    assert "max_active_paths" not in kwargs
    assert not (path / "bpe.vocab").exists()


def test_load_recognizer_with_words_uses_beam_bpe_and_per_stream_hotwords(
    tmp_path, monkeypatch
) -> None:
    path = _model_dir(tmp_path, TOKENS)
    store = WordStore(tmp_path / "words.json")
    store.save(
        presets=(),
        strength="normal",
        words="Tea = tee\nPhilips Hue = phillips hue",
    )
    monkeypatch.setattr(models.sherpa_onnx, "OfflineRecognizer", _Offline)
    _Offline.created.clear()
    _Offline.streams.clear()
    _Offline.text = "phillips hue"

    transcriber = models.load_recognizer(path, "tdt-int8", 2, words=store)

    kwargs = _Offline.created[-1]
    assert kwargs["decoding_method"] == "modified_beam_search"
    assert kwargs["max_active_paths"] == 4
    assert kwargs["modeling_unit"] == "bpe"
    assert kwargs["bpe_vocab"] == str(path / "bpe.vocab")
    vocab = (path / "bpe.vocab").read_text(encoding="utf-8")
    assert "<unk>\t0\n" in vocab
    assert "▁T\t-1\n" in vocab

    samples = np.ones(16, dtype=np.float32)
    assert transcriber.transcribe(samples, 16000) == "Philips Hue"
    assert _Offline.streams[-1].hotwords == "Tea :3.0/Philips Hue :3.0"

    first_plan = store.booster.plan(store.snapshot)
    assert store.booster.plan(store.snapshot) is first_plan

    store.save(presets=(), strength="high", words=store.snapshot.words)
    _Offline.text = "phillips hue"
    assert transcriber.transcribe(samples, 16000) == "Philips Hue"
    assert _Offline.streams[-1].hotwords == "Tea :4.0/Philips Hue :4.0"
    assert len(_Offline.created) == 1
    assert store.booster.plan(store.snapshot) is not first_plan


def test_existing_bpe_vocab_is_preferred(tmp_path) -> None:
    model = _model_dir(tmp_path, TOKENS)
    vocab = model / "bpe.vocab"
    vocab.write_text("own vocabulary\n", encoding="utf-8")

    assert models._ensure_bpe_vocab(model, model / "tokens.txt") == vocab
    assert vocab.read_text(encoding="utf-8") == "own vocabulary\n"


def test_hotword_scores_by_kind_and_strength(tmp_path) -> None:
    tokens = _write_tokens(tmp_path / "tokens.txt", TOKENS)
    store = WordStore(tmp_path / "words.json")

    cases = (
        ("low", "2.0", "1.0"),
        ("normal", "3.0", "1.5"),
        ("high", "4.0", "2.0"),
    )
    for strength, transducer_score, streaming_score in cases:
        snapshot = store.save(presets=(), strength=strength, words="Tea")
        assert (
            models.WordBooster("transducer", tokens).plan(snapshot).hotwords
            == f"Tea :{transducer_score}"
        )
        assert (
            models.WordBooster("streaming", tokens).plan(snapshot).hotwords
            == f"Tea :{streaming_score}"
        )


def test_encodable_filter_strips_accents_and_drops_unencodable_words(
    tmp_path,
) -> None:
    tokens = _write_tokens(
        tmp_path / "tokens.txt",
        [
            "<unk> 0",
            "▁c 1",
            "▁a 2",
            "▁f 3",
            "▁e 4",
            "▁s 5",
            "▁t 6",
            "▁r 7",
            "▁o 8",
            "▁m 9",
            "▁7 10",
        ],
    )
    store = WordStore(tmp_path / "words.json")
    store.save(
        presets=(),
        strength="normal",
        words="café\nstraße\nroom7\nroom2\nz-wave",
    )
    booster = models.WordBooster("transducer", tokens)

    plan = booster.plan(store.snapshot)

    assert plan.hotwords == "cafe :3.0/strasse :3.0/room7 :3.0"
    assert plan.unboosted == ("room2", "z-wave")


def test_bpe_write_failure_falls_back_to_greedy_but_keeps_fixes(
    tmp_path, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = _model_dir(tmp_path, TOKENS)
    store = WordStore(tmp_path / "words.json")
    store.save(presets=(), strength="normal", words="Tea = tee")

    def fail_replace(src, dst):
        raise OSError("read-only model directory")

    monkeypatch.setattr(models.os, "replace", fail_replace)
    monkeypatch.setattr(models.sherpa_onnx, "OfflineRecognizer", _Offline)
    _Offline.created.clear()
    _Offline.streams.clear()
    _Offline.text = "tee"

    with caplog.at_level(logging.WARNING, logger="wyoming_parakeet.models"):
        transcriber = models.load_recognizer(path, "tdt-int8", 2, words=store)

    kwargs = _Offline.created[-1]
    assert kwargs["decoding_method"] == "greedy_search"
    assert "bpe_vocab" not in kwargs
    assert not (path / "bpe.vocab").exists()
    assert not list(path.glob(".bpe-*.tmp"))
    assert store.booster is not None and store.booster.enabled is False
    assert store.unboosted == ("Tea",)
    assert transcriber.transcribe(np.ones(8, dtype=np.float32), 16000) == "Tea"
    assert any(
        "word list boosting unavailable" in record.getMessage()
        for record in caplog.records
    )


def test_non_boosting_models_still_apply_spelling_fixes(tmp_path, monkeypatch) -> None:
    path = _model_dir(tmp_path, TOKENS)
    store = WordStore(tmp_path / "words.json")
    store.save(
        presets=(),
        strength="normal",
        words="Tea = tee\nPhilips Hue = phillips hue",
    )
    monkeypatch.setattr(models.sherpa_onnx, "OfflineRecognizer", _Offline)
    _Offline.created.clear()
    _Offline.streams.clear()
    _Offline.text = "philips hue"

    transcriber = models.load_recognizer(path, "ctc-int8", 2, words=store)
    assert "decoding_method" not in _Offline.created[-1]
    assert store.booster is None
    assert transcriber.transcribe(np.ones(8, dtype=np.float32), 16000) == "Philips Hue"

    _Offline.text = "phillips hue"
    cohere = models.CohereTranscriber(_Offline(), "cohere-nano-int8", store)
    assert cohere.transcribe(np.ones(8, dtype=np.float32), 16000) == "Philips Hue"
    canary = models.CanaryTranscriber(_Offline(), "canary-int8", store)
    assert canary.transcribe(np.ones(8, dtype=np.float32), 16000, "en") == "Philips Hue"


def test_streaming_session_pins_snapshot_and_uses_streaming_scores(
    tmp_path, monkeypatch
) -> None:
    path = _model_dir(tmp_path, TOKENS)
    store = WordStore(tmp_path / "words.json")
    store.save(
        presets=(),
        strength="normal",
        words="Tea = tee\nPhilips Hue = phillips hue",
    )
    monkeypatch.setattr(models.sherpa_onnx, "OnlineRecognizer", _Online)
    _Online.created.clear()
    _Online.streams.clear()
    _Online.text = "phillips hue"

    transcriber = models.load_recognizer(path, "nemotron-int8", 2, words=store)

    kwargs = _Online.created[-1]
    assert kwargs["decoding_method"] == "modified_beam_search"
    assert kwargs["modeling_unit"] == "bpe"
    session = transcriber.start_stream()
    assert _Online.streams[-1].hotwords == "Tea :1.5/Philips Hue :1.5"

    store.save(presets=(), strength="low", words="Tea = tee")
    assert session.finish() == "Philips Hue"
    new_session = transcriber.start_stream()
    assert _Online.streams[-1].hotwords == "Tea :1.0"
    assert new_session.finish() == "phillips hue"


def test_corrector_exception_returns_raw_transcript(
    tmp_path, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = _model_dir(tmp_path, TOKENS)
    store = WordStore(tmp_path / "words.json")
    store.save(presets=(), strength="normal", words="Tea = tee")
    monkeypatch.setattr(models.sherpa_onnx, "OfflineRecognizer", _Offline)
    _Offline.created.clear()
    _Offline.streams.clear()
    _Offline.text = "tee"

    def fail_fix(self, text):
        raise RuntimeError("word list broke")

    monkeypatch.setattr(words_module.Corrector, "fix", fail_fix)
    transcriber = models.load_recognizer(path, "tdt-int8", 2, words=store)

    with caplog.at_level(logging.ERROR, logger="wyoming_parakeet.models"):
        text = transcriber.transcribe(np.ones(8, dtype=np.float32), 16000)

    assert text == "tee"
    assert any(
        "word list correction failed" in record.getMessage()
        for record in caplog.records
    )


def test_create_stream_hotwords_failure_falls_back_and_keeps_transcript(
    tmp_path, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = WordStore(tmp_path / "words.json")
    store.save(presets=(), strength="normal", words="Tea = tee")

    class _Booster:
        enabled = True

        def plan(self, snapshot):
            return SimpleNamespace(hotwords="Tea :3.0", unboosted=())

    store.set_booster(_Booster())

    class _Rec:
        def __init__(self) -> None:
            self.calls: list[tuple] = []

        def create_stream(self, *args):
            self.calls.append(args)
            if args:
                raise RuntimeError("sherpa rejected hotwords")
            return _Stream(None)

        def decode_stream(self, stream: _Stream) -> None:
            stream.result = SimpleNamespace(text="tee")

    recognizer = _Rec()
    transcriber = models.ParakeetTranscriber(recognizer, "tdt-int8", store)

    with caplog.at_level(logging.ERROR, logger="wyoming_parakeet.models"):
        text = transcriber.transcribe(np.ones(8, dtype=np.float32), 16000)

    assert text == "Tea"
    assert recognizer.calls == [("Tea :3.0",), ()]
    assert any(
        "creating a stream with hotwords failed" in record.getMessage()
        for record in caplog.records
    )


def test_cli_word_list_defaults(tmp_path) -> None:
    from wyoming_parakeet.__main__ import build_parser

    parser = build_parser()
    args = parser.parse_args(["--model-dir", str(tmp_path)])
    assert args.word_lists is False
    assert args.words_file == ""

    args = parser.parse_args(
        [
            "--model-dir",
            str(tmp_path),
            "--word-lists",
            "--words-file",
            str(tmp_path / "words.json"),
        ]
    )
    assert args.word_lists is True
    assert args.words_file == str(tmp_path / "words.json")


def test_word_list_state_for_the_log(tmp_path) -> None:
    store = WordStore(tmp_path / "words.json")
    store.save(presets=(), strength="high", words="Tea\nCoffee")

    assert models.word_list_state(None) == "word lists off"
    assert models.word_list_state(store) == "word lists on (2 words, fixes only)"
    store.set_booster(
        models.WordBooster("transducer", _write_tokens(tmp_path / "tokens.txt", TOKENS))
    )
    assert models.word_list_state(store) == "word lists on (2 words, strength high)"


@pytest.mark.parametrize("word", ["AC／DC", "Room ：bad", "Test ℅ home", "a/b", "a:b"])
def test_hotword_separators_never_reach_sherpa(word: str) -> None:
    chars = frozenset("ACDRTabcdehmorst/:")
    assert models._encodable_form(word, chars) is None
