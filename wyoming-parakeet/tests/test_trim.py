"""Trim silence around VAD-detected speech before batch decoding."""

from __future__ import annotations

import numpy as np
import pytest

from wyoming_parakeet.trim import (
    HEAD_PAD_SECONDS,
    MIN_KEPT_SECONDS,
    TAIL_PAD_SECONDS,
    trim_silence,
)

RATE = 16000


def _background(total_seconds: float, rms: float = 0.0005) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.standard_normal(int(total_seconds * RATE)) * rms).astype(np.float32)


def _tone(samples: np.ndarray, seconds: tuple[float, float], rms: float) -> None:
    start, end = (int(seconds[0] * RATE), int(seconds[1] * RATE))
    t = np.arange(end - start) / RATE
    samples[start:end] += (rms * np.sqrt(2) * np.sin(2 * np.pi * 200 * t)).astype(
        np.float32
    )


def test_without_a_detected_stop_the_full_buffer_is_kept() -> None:
    samples = _background(2.0)
    assert trim_silence(samples, RATE) == (0, len(samples))
    assert trim_silence(samples, RATE, speech_start=8000) == (0, len(samples))
    assert trim_silence(samples, RATE, speech_end=16000) == (0, len(samples))


def test_keeps_the_pads_around_detected_speech() -> None:
    samples = _background(4.0)
    _tone(samples, (1.5, 2.0), rms=0.2)

    start, end = trim_silence(samples, RATE, 1.5 * RATE, 2.0 * RATE)

    assert start == int((1.5 - HEAD_PAD_SECONDS) * RATE)
    assert end == int((2.0 + TAIL_PAD_SECONDS) * RATE)


def test_head_safety_keeps_a_soft_word_the_vad_missed() -> None:
    samples = _background(5.0)
    _tone(samples, (2.0, 2.5), rms=0.2)  # VAD-detected speech
    _tone(samples, (0.6, 0.8), rms=0.05)  # soft word well before speech_start

    start, end = trim_silence(samples, RATE, 2.0 * RATE, 2.5 * RATE)

    assert start == 1600  # 0.5 s before the soft word's 20 ms frame
    assert end == int((2.5 + TAIL_PAD_SECONDS) * RATE)


def test_tail_safety_keeps_a_soft_word_the_vad_missed() -> None:
    samples = _background(5.0)
    _tone(samples, (1.0, 1.5), rms=0.2)
    _tone(samples, (3.5, 3.7), rms=0.05)

    start, end = trim_silence(samples, RATE, 1.0 * RATE, 1.5 * RATE)

    assert start == int((1.0 - HEAD_PAD_SECONDS) * RATE)
    assert end == int((3.7 + TAIL_PAD_SECONDS) * RATE)


def test_noisy_room_is_not_trimmed_away() -> None:
    frame = int(0.02 * RATE)
    count = int(4.0 * RATE) // frame
    # A bursty room noise: mostly loud frames, with a quiet 12 % keeping the
    # 10th percentile low, so the loud frames stay above the audible threshold.
    levels = np.full(count, 0.05)
    levels[::8] = 0.005
    rng = np.random.default_rng(1)
    samples = (
        (rng.standard_normal(count * frame).reshape(count, frame) * levels[:, None])
        .astype(np.float32)
        .reshape(-1)
    )
    _tone(samples, (2.0, 2.5), rms=0.2)

    start, end = trim_silence(samples, RATE, 2.0 * RATE, 2.5 * RATE)

    assert start == 0
    assert end == len(samples)


def test_never_returns_less_than_one_second_when_available() -> None:
    samples = _background(4.0)
    _tone(samples, (0.1, 0.2), rms=0.2)  # far shorter than one second

    start, end = trim_silence(samples, RATE, 0.1 * RATE, 0.2 * RATE)

    assert end - start >= int(MIN_KEPT_SECONDS * RATE)
    # Extends into the tail first, keeping the same head.
    assert start == 0
    assert end == int(MIN_KEPT_SECONDS * RATE)


def test_short_buffer_is_kept_whole() -> None:
    samples = _background(0.5)
    _tone(samples, (0.1, 0.2), rms=0.2)

    assert trim_silence(samples, RATE, 0.1 * RATE, 0.2 * RATE) == (0, len(samples))


def test_never_extends_outside_the_buffer() -> None:
    samples = _background(2.0)
    _tone(samples, (0.1, 0.2), rms=0.2)
    _tone(samples, (1.8, 1.9), rms=0.05)

    start, end = trim_silence(samples, RATE, 0.1 * RATE, 0.2 * RATE)

    assert 0 <= start < end <= len(samples)


@pytest.mark.parametrize("rate", [8000, 24000])
def test_uses_the_buffer_sample_rate(rate: int) -> None:
    samples = np.zeros(rate * 3, dtype=np.float32)
    samples[rate : rate + rate // 2] = 0.2

    start, end = trim_silence(samples, rate, rate, rate + rate // 2)

    assert start == int(rate * (1.0 - HEAD_PAD_SECONDS))
    assert end == int(rate * (1.5 + TAIL_PAD_SECONDS))


@pytest.mark.parametrize("word", [(0.4, 0.6), (3.6, 3.8)])
def test_noise_gated_audio_keeps_a_soft_word_outside_the_detected_speech(word) -> None:
    samples = np.zeros(5 * RATE, dtype=np.float32)  # the device mutes its pauses
    _tone(samples, (1.5, 3.0), rms=0.15)
    _tone(samples, word, rms=0.03)
    start, end = trim_silence(samples, RATE, 1.5 * RATE, 3.0 * RATE)
    assert start <= word[0] * RATE and end >= word[1] * RATE


def test_a_long_command_does_not_pass_as_its_own_noise_floor() -> None:
    samples = _background(12.0)
    _tone(samples, (0.0, 10.0), rms=0.15)
    _tone(samples, (10.6, 10.8), rms=0.05)
    _start, end = trim_silence(samples, RATE, 0.0, 10.0 * RATE)
    assert end >= 10.8 * RATE
