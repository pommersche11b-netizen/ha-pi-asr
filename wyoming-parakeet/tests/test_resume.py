"""Resume listening: hold the detected end while its text decodes."""

from __future__ import annotations

import asyncio
import threading
import time

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event

from wyoming_parakeet import __main__ as main_module
from wyoming_parakeet.early import EarlyDecoder, SectionSettings
from wyoming_parakeet.handler import ParakeetAsrHandler
from wyoming_parakeet.vad import (
    EARLY_SILENCE_SECONDS,
    WINDOW,
    Endpointer,
    PauseWatcher,
    VadPool,
)

RATE = 16000
CHUNK = 1024
SILENCE = 0
SPEECH = 3000


class Aborted(Exception):
    pass


class HoldDetector:
    def __init__(self, threshold: float = 0.02, hold_windows: int = 1) -> None:
        self.threshold = threshold
        self.hold_windows = max(1, hold_windows)
        self.reset()

    def reset(self) -> None:
        self._speaking = False
        self._silence = 0

    def accept_waveform(self, samples: np.ndarray) -> None:
        speech = bool(samples.size and np.max(np.abs(samples)) > self.threshold)
        if speech:
            self._speaking = True
            self._silence = 0
        elif self._speaking:
            self._silence += 1
            if self._silence >= self.hold_windows:
                self._speaking = False
                self._silence = 0

    def is_speech_detected(self) -> bool:
        return self._speaking

    def empty(self) -> bool:
        return True


class OnsetDetector(HoldDetector):
    def __init__(
        self, threshold: float = 0.02, hold_seconds: float = EARLY_SILENCE_SECONDS
    ) -> None:
        super().__init__(threshold, hold_windows=round(hold_seconds * RATE / WINDOW))
        self.speech_hold = max(1, round(0.25 * RATE / WINDOW))

    def reset(self) -> None:
        super().reset()
        self._speech = 0

    def accept_waveform(self, samples: np.ndarray) -> None:
        speech = bool(samples.size and np.max(np.abs(samples)) > self.threshold)
        if speech:
            self._silence = 0
            if self._speaking:
                self._speech = 0
                return
            self._speech += 1
            if self._speech >= self.speech_hold:
                self._speaking = True
                self._speech = 0
        else:
            self._speech = 0
            if self._speaking:
                self._silence += 1
                if self._silence >= self.hold_windows:
                    self._speaking = False
                    self._silence = 0


class ResumePool(VadPool):
    def __init__(self, silence_seconds: float = 0.32) -> None:
        super().__init__(
            model="unused",
            silence_seconds=silence_seconds,
            early_pause_seconds=EARLY_SILENCE_SECONDS,
        )
        self.thread_id = threading.get_ident()

    def may_hold_speech(self, samples, rate) -> bool:
        return False

    def _build(self, silence_seconds: float) -> Endpointer:
        hold = round(silence_seconds * RATE / WINDOW)
        return Endpointer(HoldDetector(hold_windows=hold), silence_seconds)

    def _build_watcher(self) -> PauseWatcher:
        return PauseWatcher(OnsetDetector())


class Transcriber:
    def __init__(self, text: str = "text", *, block_at: int | None = None) -> None:
        self.text = text
        self.block_at = block_at
        self.calls: list[tuple[int, int]] = []
        self.cancel_calls = 0
        self.started = threading.Event()
        self.release = threading.Event()
        self._cancel = threading.Event()
        self._wake = threading.Event()

    def cancel(self) -> None:
        self.cancel_calls += 1
        self._cancel.set()
        self._wake.set()

    def allow(self) -> None:
        self.release.set()
        self._wake.set()

    def transcribe(self, samples, rate, language=None) -> str:
        index = len(self.calls)
        self.calls.append((int(samples.size), int(rate)))
        self._cancel.clear()
        self.started.set()
        if self.block_at == index:
            deadline = time.monotonic() + 8  # a failed test must not hang
            while not self.release.is_set() and time.monotonic() < deadline:
                if self._cancel.is_set():
                    raise Aborted("aborted")
                self._wake.wait(1.0)
                self._wake.clear()
            if self._cancel.is_set():
                raise Aborted("aborted")
        return self.text


class NoCancelTranscriber(Transcriber):
    cancel = None  # type: ignore[assignment]


class Recorder(ParakeetAsrHandler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sent: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.sent.append(event)


def _handler(
    transcriber=None,
    *,
    pool=None,
    resume: bool = True,
    early: bool = False,
    section: bool = False,
    **kwargs,
) -> Recorder:
    transcriber = transcriber or Transcriber()
    lock = asyncio.Lock()
    decoder = EarlyDecoder(transcriber, lock)
    kwargs.setdefault("variant", "tdt-int8")
    return Recorder(
        object(),
        object(),
        transcriber,
        lock=lock,
        vad_pool=pool if pool is not None else ResumePool(),
        early_decoder=decoder,
        section_decode=section,
        resume_listening=resume,
        early_decode=early,
        **kwargs,
    )


def _chunk(amplitude: int, frames: int = CHUNK) -> Event:
    values = np.full(frames, amplitude, dtype=np.int16)
    return AudioChunk(audio=values.tobytes(), rate=RATE, width=2, channels=1).event()


async def _begin(handler, *, transcribe: bool = False) -> None:
    if transcribe:
        await handler.handle_event(Event("transcribe", {"language": "en"}))
    await handler.handle_event(AudioStart(rate=RATE, width=2, channels=1).event())


async def _feed(handler, amplitude: int, chunks: int, frames: int = CHUNK) -> None:
    for _ in range(chunks):
        await handler.handle_event(_chunk(amplitude, frames))


async def _until(predicate, timeout: float = 5.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0)


def _types(handler) -> list[str]:
    return [event.type for event in handler.sent]


def _transcripts(handler) -> list[str]:
    return [e.data["text"] for e in handler.sent if e.type == "transcript"]


# ------------------------------------------------------------ endpointer


def test_endpointer_hold_resume_and_stop_again() -> None:
    ep = Endpointer(HoldDetector(hold_windows=2), 0.32)
    ep.reset(hold=True)
    speech = np.full(CHUNK, 0.5, dtype=np.float32)
    silence = np.zeros(CHUNK, dtype=np.float32)
    events = []
    for _ in range(20):
        events += ep.process(speech)
    events += ep.process(silence)
    events += ep.process(silence)
    assert [e.kind for e in events] == ["started", "stopped"]
    assert ep.stopped_at is not None and ep.speech_end_seconds is not None
    first = ep.stopped_at
    # Trailing silence keeps the last stop.
    assert ep.process(silence) == []
    assert ep.stopped_at == first
    resumed = ep.process(speech)
    assert any(e.kind == "resumed" for e in resumed)
    assert ep.stopped_at is None and ep.speech_end_seconds is None
    for _ in range(20):
        ep.process(speech)
    second = ep.process(silence)
    assert [e.kind for e in second] == ["stopped"]


def test_pool_reuse_does_not_leak_hold() -> None:
    pool = ResumePool()
    held = pool.acquire(0.32, hold=True)
    assert held.hold is True
    pool.release(held)
    plain = pool.acquire(0.32)
    assert plain.hold is False
    speech = np.full(CHUNK, 0.5, dtype=np.float32)
    silence = np.zeros(CHUNK, dtype=np.float32)
    for _ in range(20):
        plain.process(speech)
    out = []
    for _ in range(12):
        out += plain.process(silence)
    assert any(e.kind == "stopped" for e in out)
    # No scoring after stop when hold was not requested.
    assert plain.process(speech) == []


# ------------------------------------------------------------ handler


@pytest.mark.asyncio
async def test_option_off_unchanged() -> None:
    tr = Transcriber("hello")
    h = _handler(tr, resume=False)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)
    assert _transcripts(h) == ["hello"]
    assert _types(h).count("voice-stopped") == 1
    assert _types(h).count("voice-started") == 1


@pytest.mark.asyncio
async def test_no_resume_answers_at_stop_without_wait() -> None:
    tr = Transcriber("hi")
    h = _handler(tr, resume=True, early=False)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)
    await _until(lambda: _transcripts(h) == ["hi"])
    assert _types(h).count("voice-stopped") == 1
    assert _types(h).count("voice-started") == 1


@pytest.mark.asyncio
async def test_speech_resumes_before_text_goes_out() -> None:
    tr = Transcriber("done", block_at=0)
    h = _handler(tr, resume=True, early=False)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)  # stop detected, final decode blocks
    await _until(lambda: tr.started.is_set())
    assert h._ending is not None
    assert not _transcripts(h)
    assert "voice-stopped" not in _types(h)
    await _feed(h, SPEECH, 20)  # speech resumes while ending
    assert h._ending is None
    await _feed(h, SILENCE, 6)  # ends again, decode now runs normally
    await _until(lambda: _transcripts(h) == ["done"])
    assert h._resumes == 0  # reset with the command
    assert _types(h).count("voice-started") == 1


@pytest.mark.asyncio
async def test_stop_and_resume_in_one_chunk_is_no_end() -> None:
    tr = Transcriber("one")
    h = _handler(tr, resume=True, early=False)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    # A large chunk containing silence long enough to stop and then speech.
    big_frames = (round(0.4 * RATE) // CHUNK + 1) * CHUNK + 4 * CHUNK
    values = np.concatenate(
        [
            np.zeros(round(0.5 * RATE), dtype=np.int16),
            np.full(big_frames - round(0.5 * RATE), SPEECH, dtype=np.int16),
        ]
    )
    event = AudioChunk(audio=values.tobytes(), rate=RATE, width=2, channels=1).event()
    await h.handle_event(event)
    assert h._ending is None
    assert "voice-stopped" not in _types(h)
    await _feed(h, SILENCE, 6)
    await _until(lambda: _transcripts(h))
    assert _types(h).count("voice-stopped") == 1


@pytest.mark.asyncio
async def test_audio_stop_while_ending_uses_detected_end_and_no_trailing_audio() -> (
    None
):
    tr = Transcriber("end", block_at=0)
    h = _handler(tr, resume=True, early=False)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)
    await _until(lambda: tr.started.is_set())
    assert h._ending is not None
    ending_bytes = h._ending.stop_bytes
    await _feed(h, SILENCE, 4)  # trailing silence arrives while ending
    stop_task = asyncio.create_task(h.handle_event(Event("audio-stop")))
    await asyncio.sleep(0)
    tr.allow()
    await asyncio.wait_for(stop_task, 2)
    await _until(lambda: _transcripts(h) == ["end"])
    assert h._ending is None
    assert len(h._pcm) <= ending_bytes
    assert _types(h).count("voice-stopped") == 1
    assert h._resumes == 0


@pytest.mark.asyncio
async def test_disconnect_clears_ending() -> None:
    tr = Transcriber("x", block_at=0)
    h = _handler(tr, resume=True, early=False)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)
    await _until(lambda: tr.started.is_set())
    await h.disconnect()
    assert h._ending is None
    assert tr.cancel_calls >= 1
    await _until(lambda: not h._early_decoder._attempts)
    assert _transcripts(h) == []


@pytest.mark.asyncio
async def test_audio_start_while_ending_answers_pending_first() -> None:
    tr = Transcriber("first", block_at=0)
    h = _handler(tr, resume=True, early=False)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)
    await _until(lambda: tr.started.is_set())
    task = asyncio.create_task(
        h.handle_event(Event("audio-start", {"rate": RATE, "width": 2, "channels": 1}))
    )
    await asyncio.sleep(0)
    tr.allow()
    await asyncio.wait_for(task, 2)
    assert _transcripts(h)[0] == "first"


@pytest.mark.asyncio
async def test_no_cancel_transcriber_runs_out_and_is_ignored() -> None:
    tr = NoCancelTranscriber("late")
    h = _handler(tr, resume=True, early=False)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)
    await _until(lambda: tr.started.is_set())
    await _feed(h, SPEECH, 20)  # resume cancels: no cancel() available
    assert h._ending is None
    await _feed(h, SILENCE, 6)
    await _until(lambda: _transcripts(h) == ["late"])
    assert h._ending is None


@pytest.mark.asyncio
async def test_failing_final_attempt_falls_back_to_normal_decode() -> None:
    tr = Transcriber("ok", block_at=None)
    original = tr.transcribe

    def transcribe(samples, rate, language=None):
        if not tr.calls:
            tr.calls.append((int(samples.size), int(rate)))
            raise RuntimeError("boom")
        return original(samples, rate, language)

    tr.transcribe = transcribe  # type: ignore[method-assign]
    h = _handler(tr, resume=True, early=False)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)
    await _until(lambda: _transcripts(h) == ["ok"])
    assert h._ending is None


class AudioTranscriber(Transcriber):
    """Keeps the audio it was given and names each spoken part by its level."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.audio: list[np.ndarray] = []
        self.block_always = False

    def transcribe(self, samples, rate, language=None) -> str:
        self.audio.append(samples.copy())
        if self.block_always:
            self.block_at = len(self.calls)
        super().transcribe(samples, rate, language)
        levels = np.round(np.asarray(samples) * 32768).astype(int)
        parts = []
        for level in levels[levels > 0]:
            if not parts or parts[-1] != level:
                parts.append(int(level))
        return " ".join(str(part) for part in parts)


async def _ending(h) -> None:
    await _until(lambda: h._ending is not None and h._ending.attempt.holds_lock)


@pytest.mark.asyncio
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("section", [False, True])
async def test_resuming_twice_keeps_every_part_once(early, section, caplog) -> None:
    caplog.set_level("INFO")
    tr = AudioTranscriber()
    tr.block_always = True
    h = _handler(tr, early=early, section=section, pool=ResumePool(0.96))
    await _begin(h)
    for level in (3000, 4000, 5000):
        await _feed(h, level, 80)  # 5.1 s, long enough for a section
        await _feed(h, SILENCE, 6)
        if early and level == 3000:  # later ones may wait behind the section
            await _until(lambda: h._early_attempt and h._early_attempt.range)
        await _feed(h, SILENCE, 12)
        await _until(lambda: h._ending is not None)
        assert _transcripts(h) == []
    tr.block_always = False
    tr.block_at = None
    tr.allow()
    await _until(lambda: _transcripts(h))
    assert _transcripts(h) == ["3000 4000 5000"]
    assert _types(h).count("voice-started") == 1
    assert _types(h).count("voice-stopped") == 1
    assert "went on 2x after the detected end" in caplog.text
    assert ("1 section done while you spoke" in caplog.text) is (early and section)


@pytest.mark.asyncio
async def test_resume_sections_with_overlap_joins_repeated_words(caplog) -> None:
    caplog.set_level("INFO")
    tr = AudioTranscriber()
    tr.block_always = True
    settings = SectionSettings(
        min_seconds=4.0,
        pause_seconds=0.5,
        soft_seconds=8.0,
        overlap_seconds=1.0,
    )
    h = _handler(
        tr,
        early=True,
        section=True,
        pool=ResumePool(0.96),
        section_settings=settings,
    )
    await _begin(h)
    for level in (3000, 4000, 5000):
        await _feed(h, level, 80)
        await _feed(h, SILENCE, 6)
        if level == 3000:
            await _until(lambda: h._early_attempt and h._early_attempt.range)
        await _feed(h, SILENCE, 12)
        await _until(lambda: h._ending is not None)
        assert _transcripts(h) == []
    tr.block_always = False
    tr.block_at = None
    tr.allow()
    await _until(lambda: _transcripts(h))
    assert _transcripts(h) == ["3000 4000 5000"]
    assert "1 section done while you spoke" in caplog.text
    assert len(tr.audio) == 2
    second = np.round(np.asarray(tr.audio[1]) * 32768).astype(int)
    positive = second[second > 0]
    assert positive.size > 0
    assert int(positive[0]) == 3000
    assert int(positive[-1]) == 5000


@pytest.mark.asyncio
async def test_max_seconds_while_ending_uses_the_detected_end() -> None:
    tr = AudioTranscriber(block_at=0)
    h = _handler(tr, max_seconds=2.0)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)
    await _ending(h)
    stop = h._ending.stop_bytes
    task = asyncio.create_task(_feed(h, SILENCE, 12))
    await _until(lambda: h._ending is None)
    tr.allow()
    await asyncio.wait_for(task, 2)
    assert _transcripts(h) == ["3000"]
    assert len(tr.audio) == 1
    assert len(tr.audio[0]) * 2 <= stop


@pytest.mark.asyncio
async def test_trailing_audio_stays_out_of_diagnosis_and_recording(monkeypatch) -> None:
    tr = AudioTranscriber(block_at=0)
    h = _handler(tr)
    saved = []
    monkeypatch.setattr(h, "_schedule_save", saved.append)
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)
    await _ending(h)
    stop, received = h._ending.stop_bytes, h._ending.arrival.received_seconds
    await _feed(h, SILENCE, 15)
    assert h._arrival.received_seconds > received
    tr.allow()
    await _until(lambda: _transcripts(h))
    assert len(saved[0].samples) * 2 == stop


@pytest.mark.asyncio
async def test_second_connection_waits_and_gets_its_own_text() -> None:
    tr = AudioTranscriber(block_at=0)
    first = _handler(tr, early=True)
    second = _handler(tr, early=True)
    second._lock = first._lock
    second._early_decoder = first._early_decoder
    await _begin(first)
    await _feed(first, 3000, 20)
    await _feed(first, SILENCE, 6)
    await _ending(first)
    await _begin(second)
    await _feed(second, 4000, 20)
    await _feed(second, SILENCE, 6)
    await _until(lambda: second._ending is not None)
    tr.allow()
    await _until(lambda: _transcripts(first) and _transcripts(second))
    assert _transcripts(first) == ["3000"]
    assert _transcripts(second) == ["4000"]
    assert first._early_decoder._real_waiters == 0


@pytest.mark.asyncio
async def test_noise_only_the_watcher_hears_does_not_extend() -> None:
    tr = AudioTranscriber(block_at=0)
    h = _handler(tr, early=True, pool=ResumePool(0.96))
    await _begin(h)
    await _feed(h, SPEECH, 30)
    await _feed(h, SILENCE, 18)
    await _until(lambda: h._ending is not None)
    h._watcher._detector.threshold = 0.0  # the endpointer stays at 0.02
    await _feed(h, 300, 10)
    await _feed(h, SILENCE, 10)
    assert h._ending is not None
    assert h._ending.watcher_resumed_ms is not None
    tr.allow()
    await _until(lambda: _transcripts(h))
    assert _transcripts(h) == ["3000"]


@pytest.mark.asyncio
async def test_disconnect_during_the_end_check_starts_no_decode(monkeypatch) -> None:
    tr = AudioTranscriber()
    h = _handler(tr, early=True, pool=ResumePool(0.96))
    await _begin(h)
    await _feed(h, SPEECH, 30)

    closing = []

    async def check(*args, **kwargs):
        closing.append(asyncio.create_task(h.disconnect()))
        await _until(lambda: h._closed)
        return "sound after the pause may be speech"

    monkeypatch.setattr(h, "_early_check", check)
    await _feed(h, SILENCE, 18)
    await _until(lambda: not h._early_decoder._attempts)
    await asyncio.wait_for(closing[0], 2)
    assert h._ending is None
    assert len(tr.calls) <= 1  # the early start, but no final decode
    assert h._endpointer is None


@pytest.mark.asyncio
async def test_failed_voice_stopped_write_returns_the_detector() -> None:
    h = _handler(Transcriber(block_at=0))
    await _begin(h)
    await _feed(h, SPEECH, 20)
    await _feed(h, SILENCE, 6)
    await _ending(h)

    async def broken(event) -> None:
        raise ConnectionError("gone")

    h.write_event = broken
    with pytest.raises(ConnectionError):
        await h.handle_event(Event("audio-stop"))
    assert h._endpointer is None
    await h.disconnect()


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (["--no-vad"], "--vad is off"),
        (["--vad", "--variant", "nemotron-int8"], "streaming model"),
        (["--vad"], None),
    ],
)
def test_startup_reports_resume_listening(monkeypatch, caplog, args, reason) -> None:
    seen = {}

    async def fake_serve(*_args, **kwargs):
        seen.update(kwargs)

    class Pool:
        def __init__(self, *_args, **_kwargs) -> None: ...

        def acquire(self):
            return object()

        def release(self, _endpointer) -> None: ...

    monkeypatch.setattr("wyoming_parakeet.models.load_recognizer", lambda *a, **k: 1)
    monkeypatch.setattr("wyoming_parakeet.download.ensure_model", lambda *a, **k: None)
    monkeypatch.setattr(
        "wyoming_parakeet.vad.ensure_vad_model", lambda *a, **k: "/m/vad.onnx"
    )
    monkeypatch.setattr(main_module, "VadPool", Pool)
    monkeypatch.setattr(main_module, "warm_up", lambda _transcriber: None)
    monkeypatch.setattr(main_module, "serve", fake_serve)
    caplog.set_level("INFO")
    assert main_module.main(["--model-dir", "/m", "--resume-listening", *args]) == 0
    assert seen["resume_listening"] is (reason is None)
    if reason is None:
        assert "resume listening: on" in caplog.text
    else:
        assert "--resume-listening has no effect" in caplog.text
        assert reason in caplog.text


def test_cli_resume_flag_default_and_toggle() -> None:
    parser = main_module.build_parser()
    assert parser.parse_args(["--model-dir", "/tmp/m"]).resume_listening is False
    assert (
        parser.parse_args(
            ["--model-dir", "/tmp/m", "--resume-listening"]
        ).resume_listening
        is True
    )
    assert (
        parser.parse_args(
            ["--model-dir", "/tmp/m", "--no-resume-listening"]
        ).resume_listening
        is False
    )


def test_config_and_run_sh_mention_resume_listening() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    config = (root / "config.yaml").read_text()
    run_sh = (root / "run.sh").read_text()
    assert "resume_listening: false" in config
    assert "resume_listening: bool" in config
    assert "--resume-listening" in run_sh
    assert "--no-resume-listening" in run_sh
    assert 'opt resume_listening "false"' in run_sh
    assert "resume_listening=${RESUME_LISTENING}" in run_sh


def test_help_mentions_resume_listening() -> None:
    parser = main_module.build_parser()
    help_text = parser.format_help()
    assert "--resume-listening" in help_text
