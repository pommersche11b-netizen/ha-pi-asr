"""Pause cutting for Cohere: pause shortening, audible frames, wiring."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event

from wyoming_parakeet import __main__ as main_module
from wyoming_parakeet import pauses
from wyoming_parakeet.diag import ArrivalStats
from wyoming_parakeet.handler import ParakeetAsrHandler
from wyoming_parakeet.pauses import PauseCutter

RATE = 16000
SECOND = RATE


class FakeDetector:
    """Hands back scripted 16 kHz segments; records windows and resets."""

    def __init__(self, segments: list[tuple[int, int]]) -> None:
        self._segments = list(segments)
        self._queue: list[SimpleNamespace] = []
        self.windows: list[int] = []
        self.resets = 0
        self.fail = False

    def reset(self) -> None:
        self.resets += 1
        self._queue = []

    def accept_waveform(self, samples: np.ndarray) -> None:
        if self.fail:
            raise RuntimeError("detector broke")
        self.windows.append(int(samples.size))
        for start, length in self._segments:
            self._segments = [s for s in self._segments if s != (start, length)]
            self._queue.append(
                SimpleNamespace(start=start, samples=np.zeros(length, dtype=np.float32))
            )

    def flush(self) -> None:
        pass

    def empty(self) -> bool:
        return not self._queue

    @property
    def front(self):
        return self._queue[0]

    def pop(self) -> None:
        self._queue.pop(0)


def _make_cutter(
    monkeypatch: pytest.MonkeyPatch, segments: list[tuple[int, int]]
) -> tuple[PauseCutter, FakeDetector]:
    detector = FakeDetector(segments)
    monkeypatch.setattr(pauses, "_make_detector", lambda path, max_seconds: detector)
    return PauseCutter(Path("unused"), 30), detector


def _background(seconds: float, rate: int = RATE, rms: float = 0.0005) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.standard_normal(int(seconds * rate)) * rms).astype(np.float32)


def _fill(
    samples: np.ndarray, span: tuple[float, float], value: float, rate: int = RATE
) -> None:
    start, end = (int(span[0] * rate), int(span[1] * rate))
    samples[start:end] = value


def test_middle_pause_is_shortened_with_real_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = _background(8.0)
    _fill(samples, (0.5, 1.5), 0.2)
    _fill(samples, (5.5, 6.5), 0.2)
    cutter, detector = _make_cutter(
        monkeypatch, [(int(0.5 * RATE), SECOND), (int(5.5 * RATE), SECOND)]
    )

    cut = cutter.cut(samples, RATE)

    assert cut is not samples
    expected = np.concatenate((samples[: 2 * SECOND], samples[5 * SECOND : 7 * SECOND]))
    assert np.array_equal(cut, expected)
    assert detector.windows and set(detector.windows) == {512}
    assert detector.resets >= 1


def test_pause_of_1_8_seconds_stays_untouched(monkeypatch) -> None:
    samples = _background(4.8)
    _fill(samples, (0.5, 1.5), 0.2)
    _fill(samples, (3.3, 4.3), 0.2)
    cutter, _ = _make_cutter(
        monkeypatch, [(int(0.5 * RATE), SECOND), (int(3.3 * RATE), SECOND)]
    )

    assert cutter.cut(samples, RATE) is samples


def test_quiet_speech_outside_the_segments_is_kept(monkeypatch) -> None:
    samples = _background(9.0)
    _fill(samples, (1.0, 2.0), 0.2)
    _fill(samples, (7.0, 8.0), 0.2)
    _fill(samples, (4.0, 4.5), 0.04)
    cutter, _ = _make_cutter(
        monkeypatch, [(int(1.0 * RATE), SECOND), (int(7.0 * RATE), SECOND)]
    )

    cut = cutter.cut(samples, RATE)

    assert cut is not samples
    quiet_samples = int(0.5 * RATE)
    assert int(np.count_nonzero(cut == np.float32(0.04))) >= quiet_samples


def test_nothing_detected_returns_the_input_object(monkeypatch) -> None:
    samples = _background(5.0)
    _fill(samples, (1.0, 2.0), 0.2)
    cutter, _ = _make_cutter(monkeypatch, [])

    assert cutter.cut(samples, RATE) is samples


def test_short_recordings_and_short_results_return_the_input(monkeypatch) -> None:
    short = _background(2.0)
    cutter, detector = _make_cutter(monkeypatch, [(0, SECOND)])
    assert cutter.cut(short, RATE) is short
    assert detector.windows == []

    samples = _background(6.0)
    _fill(samples, (0.0, 0.1), 0.2)
    cutter, _ = _make_cutter(monkeypatch, [(0, int(0.1 * RATE))])
    assert cutter.cut(samples, RATE) is samples


def test_non_16k_rate_maps_back_to_the_original_rate(monkeypatch) -> None:
    rate = 8000
    samples = _background(8.0, rate=rate)
    _fill(samples, (0.5, 1.5), 0.2, rate)
    _fill(samples, (5.5, 6.5), 0.2, rate)
    cutter, detector = _make_cutter(
        monkeypatch, [(int(0.5 * RATE), SECOND), (int(5.5 * RATE), SECOND)]
    )

    cut = cutter.cut(samples, rate)

    assert cut is not samples
    expected = np.concatenate((samples[: 2 * rate], samples[5 * rate : 7 * rate]))
    assert np.array_equal(cut, expected)
    assert cut.dtype == samples.dtype
    assert set(detector.windows) == {512}
    assert len(detector.windows) == len(samples) * 2 // 512


def test_detector_exception_logs_once_and_returns_the_input(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    samples = _background(5.0)
    _fill(samples, (1.0, 2.0), 0.2)
    cutter, detector = _make_cutter(monkeypatch, [(SECOND, SECOND)])
    detector.fail = True

    with caplog.at_level(logging.WARNING):
        result = cutter.cut(samples, RATE)

    assert result is samples
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None
    assert detector.resets >= 2  # reset before use and in finally


# ------------------------------------------------------------------ handler


class FakeTranscriber:
    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, int]] = []

    def transcribe(self, samples, rate, language=None) -> str:
        self.calls.append((samples, rate))
        return "hello"


class Recorder(ParakeetAsrHandler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sent: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.sent.append(event)


class FakePauseCutter:
    def __init__(self, cut_to: int | None = None) -> None:
        self.calls: list[tuple[int, int]] = []
        self.cut_to = cut_to

    def cut(self, samples: np.ndarray, rate: int) -> np.ndarray:
        self.calls.append((int(samples.size), rate))
        if self.cut_to is None or self.cut_to >= len(samples):
            return samples
        return samples[: self.cut_to]


class CaptureRecorder:
    def __init__(self) -> None:
        self.saved: list[tuple] = []

    def save(self, samples, rate, diagnosis, text, outcome) -> None:
        self.saved.append((samples, rate, diagnosis, text, outcome))


async def _settle_saves(handler: ParakeetAsrHandler) -> None:
    while handler._saves:
        await asyncio.gather(*list(handler._saves))


async def test_handler_cuts_the_batch_audio_but_keeps_the_recording_whole(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeTranscriber()
    cutter = FakePauseCutter(cut_to=SECOND)
    recorder = CaptureRecorder()
    handler = Recorder(object(), object(), fake, pause_cutter=cutter, recorder=recorder)
    payload = np.full(2 * SECOND, 1000, dtype=np.int16).tobytes()
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(AudioStart(rate=RATE, width=2, channels=1).event())
    with caplog.at_level(logging.INFO):
        await handler.handle_event(
            AudioChunk(audio=payload, rate=RATE, width=2, channels=1).event()
        )
        await handler.handle_event(Event("audio-stop", {}))
        await _settle_saves(handler)

    assert cutter.calls == [(2 * SECOND, RATE)]
    assert fake.calls[0][0].size == SECOND
    assert recorder.saved[0][0].size == 2 * SECOND
    assert ", decoded 1.0s" in caplog.text


async def test_handler_identity_cut_leaves_decoded_seconds_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeTranscriber()
    cutter = FakePauseCutter()
    handler = Recorder(object(), object(), fake, pause_cutter=cutter)
    payload = np.full(2 * SECOND, 1000, dtype=np.int16).tobytes()
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(AudioStart(rate=RATE, width=2, channels=1).event())
    with caplog.at_level(logging.INFO):
        await handler.handle_event(
            AudioChunk(audio=payload, rate=RATE, width=2, channels=1).event()
        )
        await handler.handle_event(Event("audio-stop", {}))

    assert cutter.calls == [(2 * SECOND, RATE)]
    assert fake.calls[0][0].size == 2 * SECOND
    assert "decoded " not in caplog.text


def test_decode_cuts_the_trimmed_audio_when_vad_trimmed(caplog) -> None:
    fake = FakeTranscriber()
    cutter = FakePauseCutter(cut_to=int(0.9 * SECOND))
    recorder = CaptureRecorder()
    handler = Recorder(object(), object(), fake, pause_cutter=cutter, recorder=recorder)
    samples = np.full(4 * SECOND, 0.1, dtype=np.float32)
    with caplog.at_level(logging.INFO):
        result = handler._decode(
            samples,
            RATE,
            "en",
            4.0,
            arrival=ArrivalStats(),
            speech_start=SECOND,
            speech_end=2 * SECOND,
        )

    assert result.text == "hello"
    trimmed = 28800  # 4 s clip trimmed to 0.5 s .. 2.3 s
    assert cutter.calls == [(trimmed, RATE)]
    assert fake.calls[0][0].size == int(0.9 * SECOND)
    assert ", decoded 0.9s" in caplog.text
    # Full audio still goes to the result/recording for diagnosis.
    assert result.samples is samples


class StreamingTranscriber:
    def __init__(self) -> None:
        self.fed = 0

    def start_stream(self):
        outer = self

        class Session:
            def accept(self, samples, rate) -> None:
                outer.fed += int(samples.size)

            def finish(self) -> str:
                return "streamed"

        return Session()


async def test_streaming_path_never_calls_the_pause_cutter() -> None:
    cutter = FakePauseCutter(cut_to=SECOND)
    fake = StreamingTranscriber()
    handler = Recorder(object(), object(), fake, pause_cutter=cutter)
    payload = np.full(SECOND, 1000, dtype=np.int16).tobytes()
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(AudioStart(rate=RATE, width=2, channels=1).event())
    await handler.handle_event(
        AudioChunk(audio=payload, rate=RATE, width=2, channels=1).event()
    )
    await handler.handle_event(Event("audio-stop", {}))

    assert cutter.calls == []
    assert handler.sent[-1].data["text"] == "streamed"


# ------------------------------------------------------------------ __main__


def test_pause_cuts_enabled_matches_the_variant_and_vad_setting() -> None:
    assert main_module._pause_cuts_enabled("cohere-nano-q4km", False, 0.7)
    assert main_module._pause_cuts_enabled("cohere-nano-int8", True, 2.5)
    assert not main_module._pause_cuts_enabled("cohere-nano-q4km", True, 0.7)
    assert not main_module._pause_cuts_enabled("cohere-nano-q4km", True, 1.8)
    assert not main_module._pause_cuts_enabled("tdt-int8", False, 0.7)


class _FakePool:
    def __init__(self, model, silence_seconds, **kwargs) -> None:
        self.silence_seconds = silence_seconds
        self.released = 0

    def acquire(self):
        return object()

    def release(self, endpointer) -> None:
        self.released += 1


@pytest.mark.parametrize(
    ("variant", "flags", "want_cutter", "want_ensure", "want_pool"),
    [
        ("cohere-nano-q4km", ["--no-vad"], True, 1, False),
        ("cohere-nano-q4km", ["--vad"], False, 1, True),
        (
            "cohere-nano-q4km",
            ["--vad", "--vad-silence-seconds", "2.5"],
            True,
            1,
            True,
        ),
        ("tdt-int8", ["--no-vad"], False, 0, False),
    ],
)
def test_main_wires_the_pause_cutter(
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    flags: list[str],
    want_cutter: bool,
    want_ensure: int,
    want_pool: bool,
) -> None:
    calls: dict = {"ensure_vad": 0, "served": []}

    class DummyTranscriber:
        def transcribe(self, samples, rate, language=None) -> str:
            return ""

    class FakeCutter:
        def __init__(self, model, max_seconds) -> None:
            self.model = model

    async def fake_serve(uri, transcriber, **kwargs) -> None:
        calls["served"].append(kwargs)

    def fake_ensure_vad(model_dir, allow_download=True):
        calls["ensure_vad"] += 1
        return Path("silero_vad.onnx")

    monkeypatch.setattr(main_module, "PauseCutter", FakeCutter)
    monkeypatch.setattr(main_module, "VadPool", _FakePool)
    monkeypatch.setattr(main_module, "serve", fake_serve)
    monkeypatch.setattr(
        "wyoming_parakeet.download.ensure_model", lambda *a, **k: Path("model")
    )
    monkeypatch.setattr(
        "wyoming_parakeet.models.load_recognizer", lambda *a, **k: DummyTranscriber()
    )
    monkeypatch.setattr("wyoming_parakeet.vad.ensure_vad_model", fake_ensure_vad)

    code = main_module.main(["--model-dir", "/unused", "--variant", variant, *flags])

    assert code == 0
    assert calls["ensure_vad"] == want_ensure
    served = calls["served"][-1]
    if want_cutter:
        assert isinstance(served["pause_cutter"], FakeCutter)
    else:
        assert served["pause_cutter"] is None
    assert (served["vad_pool"] is not None) is want_pool


def test_main_keeps_running_when_the_vad_model_is_missing_with_vad_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    served: list[dict] = []

    class DummyTranscriber:
        def transcribe(self, samples, rate, language=None) -> str:
            return ""

    async def fake_serve(uri, transcriber, **kwargs) -> None:
        served.append(kwargs)

    def missing_vad(model_dir, allow_download=True):
        raise FileNotFoundError("silero_vad.onnx missing")

    monkeypatch.setattr(main_module, "serve", fake_serve)
    monkeypatch.setattr(main_module, "PauseCutter", object)
    monkeypatch.setattr(
        "wyoming_parakeet.download.ensure_model", lambda *a, **k: Path("model")
    )
    monkeypatch.setattr(
        "wyoming_parakeet.models.load_recognizer", lambda *a, **k: DummyTranscriber()
    )
    monkeypatch.setattr("wyoming_parakeet.vad.ensure_vad_model", missing_vad)

    with caplog.at_level(logging.WARNING):
        code = main_module.main(
            [
                "--model-dir",
                "/unused",
                "--variant",
                "cohere-nano-q4km",
                "--no-vad",
            ]
        )

    assert code == 0
    assert served[-1]["pause_cutter"] is None
    assert "silence cutting needs the VAD model" in caplog.text
