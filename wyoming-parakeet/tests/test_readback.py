"""Reading dropped model pages back, and the handler's prepare() hook."""

from __future__ import annotations

import logging
import mmap
import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event

from wyoming_parakeet import readback
from wyoming_parakeet.handler import ParakeetAsrHandler
from wyoming_parakeet.models import GgufTranscriber
from wyoming_parakeet.readback import BLOCK_SIZE, ReadBack

needs_pagemap = pytest.mark.skipif(
    not os.access("/proc/self/pagemap", os.R_OK), reason="needs /proc/self/pagemap"
)

MIB = 1 << 20


class Model:
    """A mapped 24 MiB file whose pages can be used and dropped for real."""

    def __init__(self, path) -> None:
        self.path = path
        # A last block that is neither a whole MiB nor a whole page.
        path.write_bytes(os.urandom(MIB) * 24 + b"end" * 200_001)
        with path.open("rb") as file:
            self.map = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)

    def use(self, *blocks: int) -> None:
        # Linux also maps the pages around a touched one: stay clear of the edges.
        for block in blocks:
            middle = block * MIB + MIB // 4
            for offset in range(middle, middle + MIB // 8, mmap.PAGESIZE):
                self.map[offset]

    def unmap_pages(self) -> None:
        """Take the pages from the process; they stay in the page cache."""
        self.map.madvise(mmap.MADV_DONTNEED)

    def evict(self) -> bool:
        """Drop the file from memory for real; False where that is impossible."""
        self.unmap_pages()
        with self.path.open("rb") as file:
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return not readback._cached_pages(str(self.path)).any()


@pytest.fixture
def model(tmp_path):
    model = Model(tmp_path / "my model.gguf")
    yield model
    model.map.close()


def _run(rb: ReadBack) -> None:
    rb.start()
    if rb._thread is not None:
        rb._thread.join(5.0)
        assert not rb._thread.is_alive()


@pytest.fixture
def reads(monkeypatch):
    """Offsets the read-back thread seeks to."""
    seen: list[int] = []
    real = open

    class Spy:
        def __init__(self, file) -> None:
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            self.file.close()

        def seek(self, offset: int) -> None:
            seen.append(offset // MIB)
            self.file.seek(offset)

        def readinto(self, buffer) -> int:
            return self.file.readinto(buffer)

    def spy(path, mode="r", **options):
        file = real(path, mode, **options)
        return Spy(file) if mode == "rb" else file

    monkeypatch.setattr(readback, "open", spy, raising=False)
    return seen


@pytest.fixture
def cached(monkeypatch):
    """Pretend that only the listed blocks are in memory."""
    blocks: list[int] = []

    def pages(path) -> np.ndarray:
        size = (os.path.getsize(path) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        block = np.arange(size) * mmap.PAGESIZE // BLOCK_SIZE
        return np.isin(block, blocks)

    monkeypatch.setattr(readback, "_cached_pages", pages)
    return blocks


def _marked(size: int, *blocks: int) -> np.ndarray:
    return np.isin(np.arange(size) * mmap.PAGESIZE // BLOCK_SIZE, blocks)


@needs_pagemap
def test_only_used_and_dropped_blocks_are_read(model, reads, cached) -> None:
    rb = ReadBack(model.path)
    model.use(2, 3, 10, 24)
    rb.learn()
    cached.append(3)
    _run(rb)
    assert reads == [2, 10, 24]  # not 3, and never the unused rest


@needs_pagemap
def test_pages_that_are_only_unmapped_are_not_read(model, reads, caplog) -> None:
    caplog.set_level(logging.INFO)
    rb = ReadBack(model.path)
    model.use(*range(12))
    rb.learn()
    model.unmap_pages()
    _run(rb)
    _run(rb)
    assert reads == []
    assert caplog.text == ""


@needs_pagemap
def test_real_eviction_is_read_back_once(model, reads) -> None:
    rb = ReadBack(model.path)
    model.use(4, 15)
    rb.learn()
    if not model.evict():
        pytest.skip("this file system keeps files in memory")
    _run(rb)
    assert reads == [4, 15]
    _run(rb)  # a second command without a decode in between
    assert reads == [4, 15]


@needs_pagemap
def test_each_decode_adds_the_pages_it_used(model, reads, cached) -> None:
    rb = ReadBack(model.path)
    model.use(5)
    rb.learn()
    model.unmap_pages()
    model.use(8)
    rb.learn()
    _run(rb)
    assert reads == [5, 8]


def test_nothing_happens_before_the_first_decode(model, reads) -> None:
    rb = ReadBack(model.path)
    rb.start()
    assert rb._thread is None
    assert reads == []


def test_too_little_memory_skips_this_time_only(
    model, reads, cached, monkeypatch
) -> None:
    rb = ReadBack(model.path)
    rb._used = _marked(readback._cached_pages(rb._path).size, 1, 2)
    monkeypatch.setattr(readback, "_available_bytes", lambda: 2 * MIB - 1)
    _run(rb)
    assert reads == []
    monkeypatch.setattr(readback, "_available_bytes", lambda: 2 * MIB)
    _run(rb)
    assert reads == [1, 2]


def test_available_memory_is_plausible() -> None:
    assert 0 < readback._available_bytes() < 1 << 50


@pytest.mark.parametrize(("in_memory", "logged"), [(3, False), (2, True)])
def test_log_line_from_eight_megabytes(
    model, cached, caplog, in_memory, logged
) -> None:
    caplog.set_level(logging.INFO)
    rb = ReadBack(model.path)
    rb._used = _marked(readback._cached_pages(rb._path).size, *range(10))
    cached.extend(range(in_memory))
    _run(rb)
    assert ("dropped the model from memory" in caplog.text) is logged
    if logged:
        assert "read 8 of 10 MB back from disk" in caplog.text


def test_one_thread_at_a_time(model, monkeypatch) -> None:
    rb = ReadBack(model.path)
    rb._used = np.ones(1, dtype=bool)
    release = threading.Event()
    calls = []

    def slow(path):
        calls.append(path)
        release.wait(5.0)
        return rb._used

    monkeypatch.setattr(readback, "_cached_pages", slow)
    rb.start()
    first = rb._thread
    rb.start()
    assert rb._thread is first
    release.set()
    first.join(5.0)
    _run(rb)
    assert rb._thread is not first
    assert len(calls) == 2


def test_a_file_that_is_not_mapped_switches_it_off(tmp_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    path = tmp_path / "m.gguf"
    path.write_bytes(b"x" * BLOCK_SIZE)
    rb = ReadBack(path)
    rb.learn()
    rb.learn()
    rb.start()
    assert rb._thread is None
    assert caplog.text.count("read-back is off") == 1


def test_errors_never_reach_the_command(model, monkeypatch, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    rb = ReadBack(model.path)
    rb._used = np.ones(1, dtype=bool)
    model.path.unlink()
    _run(rb)
    assert "read-back is off" in caplog.text
    thread = rb._thread
    rb.start()
    assert rb._thread is thread

    other = ReadBack(model.path)
    other._used = np.ones(1, dtype=bool)
    monkeypatch.setattr(
        threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError())
    )
    other.start()
    assert other._disabled


def test_transcriber_learns_after_a_decode_and_prepares() -> None:
    calls = []
    session = SimpleNamespace(
        run=lambda *_a, **_k: calls.append("run") or SimpleNamespace(text="hi")
    )
    rb = SimpleNamespace(
        learn=lambda: calls.append("learn"), start=lambda: calls.append("start")
    )
    transcriber = GgufTranscriber(session, "cohere-nano-q4km", readback=rb)
    transcriber.prepare()
    assert transcriber.transcribe(np.zeros(16000, np.float32), 16000, "en") == "hi"
    assert calls == ["start", "run", "learn"]
    GgufTranscriber(session, "cohere-nano-q4km").prepare()


# ---------------------------------------------------------------------- handler


class _RecorderHandler(ParakeetAsrHandler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sent: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.sent.append(event)


class _PreparingTranscriber:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.prepares = 0
        self.calls = 0

    def prepare(self) -> None:
        self.prepares += 1
        if self.error is not None:
            raise self.error

    def transcribe(self, samples, rate, language=None) -> str:
        self.calls += 1
        return "hello world"


class _PlainTranscriber:
    def transcribe(self, samples, rate, language=None) -> str:
        return "plain"


def _pcm(seconds: float = 0.25) -> bytes:
    frames = int(seconds * 16000)
    return np.full(frames, 1000, dtype=np.int16).tobytes()


def _start(width: int = 2) -> Event:
    return AudioStart(rate=16000, width=width, channels=1).event()


def _chunk() -> Event:
    return AudioChunk(audio=_pcm(), rate=16000, width=2, channels=1).event()


async def test_prepare_called_once_per_audio_start() -> None:
    fake = _PreparingTranscriber()
    handler = _RecorderHandler(object(), object(), fake)
    for _ in range(2):
        await handler.handle_event(Event("transcribe", {}))
        await handler.handle_event(_start())
        await handler.handle_event(_chunk())
        await handler.handle_event(_chunk())
        await handler.handle_event(Event("audio-stop", {}))
    assert fake.prepares == 2
    assert fake.calls == 2
    assert handler.sent[-1].data["text"] == "hello world"


async def test_prepare_not_called_for_unsupported_format(caplog) -> None:
    fake = _PreparingTranscriber()
    handler = _RecorderHandler(object(), object(), fake)
    with caplog.at_level(logging.WARNING):
        await handler.handle_event(_start(width=1))
    assert fake.prepares == 0
    transcripts = [e for e in handler.sent if e.type == "transcript"]
    assert len(transcripts) == 1
    assert transcripts[0].data["text"] == ""


async def test_raising_prepare_does_not_break_the_command() -> None:
    fake = _PreparingTranscriber(error=RuntimeError("no read-back"))
    handler = _RecorderHandler(object(), object(), fake)
    await handler.handle_event(_start())
    await handler.handle_event(_chunk())
    await handler.handle_event(Event("audio-stop", {}))
    assert fake.prepares == 1
    assert fake.calls == 1
    assert handler.sent[-1].data["text"] == "hello world"


async def test_transcriber_without_prepare_still_works() -> None:
    handler = _RecorderHandler(object(), object(), _PlainTranscriber())
    await handler.handle_event(_start())
    await handler.handle_event(_chunk())
    await handler.handle_event(Event("audio-stop", {}))
    assert handler.sent[-1].data["text"] == "plain"
