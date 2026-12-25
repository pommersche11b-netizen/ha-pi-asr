"""Diagnostics: level statistics from the audio and warnings from the arrival."""

from __future__ import annotations

import re

import numpy as np
import pytest

from wyoming_parakeet.diag import ArrivalStats, diagnose

RATE = 16000


def _clock(times: list[float]):
    """A monotonic clock that returns ``times`` in order."""
    pending = iter(times)
    return lambda: next(pending)


def _arrival(chunk_seconds: float, chunks: int, wall_seconds: float) -> ArrivalStats:
    """Feed ``chunks`` chunks and make the whole stream take ``wall_seconds``."""
    times = [i * wall_seconds / chunks for i in range(chunks)]
    times.append(wall_seconds)
    arrival = ArrivalStats(clock=_clock(times))
    for _ in range(chunks):
        arrival.chunk(chunk_seconds)
    return arrival


def _sine(peak_dbfs: float = -20.0, noise_dbfs: float = -60.0) -> np.ndarray:
    """One second of noise, then one second of sine over the same noise."""
    rng = np.random.default_rng(0)
    n = RATE
    noise = 10 ** (noise_dbfs / 20) * rng.standard_normal(n)
    t = np.arange(n) / RATE
    tone = 10 ** (peak_dbfs / 20) * np.sin(2 * np.pi * 220 * t)
    return np.concatenate((noise, tone + noise)).astype(np.float32)


def test_levels_of_a_sine_over_noise() -> None:
    diagnosis = diagnose(_sine(), RATE, _arrival(0.5, 4, 2.0))

    # A sine's RMS is 3 dB below its peak, so -20 dBFS peak reads as -23 dBFS.
    assert diagnosis.speech_dbfs == pytest.approx(-23.0, abs=1.0)
    assert diagnosis.noise_dbfs == pytest.approx(-60.0, abs=1.0)
    assert diagnosis.snr_db > 30
    assert diagnosis.realtime == pytest.approx(1.0)
    assert diagnosis.warnings() == []


def test_lines_name_the_measurements() -> None:
    diagnosis = diagnose(_sine(), RATE, _arrival(0.5, 4, 2.0))

    assert diagnosis.stream_line().startswith("stream: 2.0s audio in 2.0s wall")
    assert "4 chunks" in diagnosis.stream_line()
    assert diagnosis.level_line().startswith("level: speech -23 dBFS")
    assert diagnosis.tag() == "snr37_rt1.00"


def test_slow_arrival_warns_about_real_time() -> None:
    # 3 s of audio took 12 s to arrive: a client that throttles its upload.
    diagnosis = diagnose(_sine(), RATE, _arrival(0.75, 4, 12.0))

    assert diagnosis.realtime == pytest.approx(0.25)
    assert any("real time" in warning for warning in diagnosis.warnings())


def test_clipping_warns() -> None:
    samples = _sine()
    samples[::100] = 1.0  # 1 % of the samples at full scale

    diagnosis = diagnose(samples, RATE, _arrival(0.5, 4, 2.0))

    assert diagnosis.clipped_percent >= 0.5
    assert any("clipped" in warning for warning in diagnosis.warnings())


def test_dc_offset_warns() -> None:
    diagnosis = diagnose(_sine() + 0.05, RATE, _arrival(0.5, 4, 2.0))

    assert diagnosis.dc_offset == pytest.approx(0.05, abs=0.01)
    assert any("DC offset" in warning for warning in diagnosis.warnings())


def test_quiet_speech_warns() -> None:
    diagnosis = diagnose(_sine(-45.0, -70.0), RATE, _arrival(0.5, 4, 2.0))

    assert diagnosis.speech_dbfs < -35
    assert any("quiet speech" in warning for warning in diagnosis.warnings())


def test_short_stream_is_not_judged_for_arrival_rate() -> None:
    # Home Assistant's pre-roll burst: 0.1 s in 0.5 s wall is not a slow client.
    diagnosis = diagnose(_sine(), RATE, _arrival(0.05, 2, 0.5))

    assert not any("real time" in warning for warning in diagnosis.warnings())


def test_silence_is_not_reported_as_a_noisy_microphone() -> None:
    # Digital silence measures 0 dB SNR by construction; warning about noise,
    # SNR or quiet speech there would invent three problems from nothing.
    diagnosis = diagnose(
        np.zeros(RATE * 2, dtype=np.float32), RATE, _arrival(0.5, 4, 2.0)
    )

    warnings = diagnosis.warnings()
    assert any("no audible speech" in warning for warning in warnings)
    assert not any("signal-to-noise" in warning for warning in warnings)
    assert not any("noise floor" in warning for warning in warnings)
    assert not any("quiet speech" in warning for warning in warnings)


def test_quiet_speech_is_not_told_to_raise_the_vad_threshold() -> None:
    # Raising vad_threshold on a quiet voice makes it less likely to be heard.
    diagnosis = diagnose(_sine(-45.0, -70.0), RATE, _arrival(0.5, 4, 2.0))

    assert not any("vad_threshold" in warning for warning in diagnosis.warnings())


def test_arrival_wall_is_frozen_at_the_last_chunk() -> None:
    arrival = ArrivalStats(clock=_clock([0.0, 1.0, 2.0]))
    arrival.chunk(0.5)
    arrival.chunk(0.5)
    arrival.freeze()

    # A later clock read (decode time) must not extend the wall figure.
    assert arrival.wall_seconds() == pytest.approx(2.0)
    assert arrival.wall_seconds() == pytest.approx(2.0)


def test_freeze_counts_the_trailing_gap_into_longest_gap() -> None:
    arrival = ArrivalStats(clock=_clock([0.0, 1.0, 4.0]))
    arrival.chunk(0.5)
    arrival.chunk(0.5)
    arrival.freeze()

    assert arrival.wall_seconds() == pytest.approx(4.0)
    assert arrival.longest_gap == pytest.approx(3.0)


def test_digital_zero_frames_are_reported_without_inventing_a_noise_floor() -> None:
    zeros = np.zeros(RATE * 2, dtype=np.float32)
    samples = np.concatenate((zeros, _sine()))
    diagnosis = diagnose(samples, RATE, _arrival(0.5, 8, 4.0))

    assert diagnosis.zero_percent == pytest.approx(50.0, abs=1.0)
    assert diagnosis.noise_dbfs == pytest.approx(-60.0, abs=2.0)
    assert diagnosis.speech_dbfs == pytest.approx(-23.0, abs=1.0)
    assert "50% digital silence (noise gate?)" in diagnosis.level_line()
    assert not any("signal-to-noise" in warning for warning in diagnosis.warnings())
    assert not any("noise floor" in warning for warning in diagnosis.warnings())


def test_all_zero_audio_uses_the_dbfs_floor_and_keeps_the_no_speech_warning() -> None:
    diagnosis = diagnose(
        np.zeros(RATE * 2, dtype=np.float32), RATE, _arrival(0.5, 4, 2.0)
    )

    assert diagnosis.speech_dbfs == pytest.approx(-96.0)
    assert diagnosis.noise_dbfs == pytest.approx(-96.0)
    assert diagnosis.zero_percent == pytest.approx(100.0)
    assert "100% digital silence (noise gate?)" in diagnosis.level_line()
    assert any("no audible speech" in w for w in diagnosis.warnings())


def test_tag_stays_filename_safe_and_short() -> None:
    diagnosis = diagnose(_sine(), RATE, _arrival(0.5, 4, 2.0))
    tag = diagnosis.tag()

    assert re.fullmatch(r"[A-Za-z0-9._-]+", tag)
    assert len(tag) <= 20


def test_one_stall_only_yields_the_gap_warning() -> None:
    # Normal 1 s chunks, then one 6 s stall before 1 s of further normal chunks.
    arrival = ArrivalStats(clock=_clock([0.0, 1.0, 2.0, 3.0, 9.0, 10.0]))
    for _ in range(5):
        arrival.chunk(1.0)
    arrival.freeze()

    diagnosis = diagnose(_sine(), RATE, arrival)
    warnings = diagnosis.warnings()

    assert diagnosis.longest_gap == pytest.approx(6.0)
    assert any("gap between audio chunks" in warning for warning in warnings)
    assert not any("slower than it is recorded" in warning for warning in warnings)


def test_slow_delivery_wording_names_device_or_network() -> None:
    diagnosis = diagnose(_sine(), RATE, _arrival(0.5, 4, 12.0))

    assert any(
        "the device or network delivers audio slower than it is recorded" in warning
        for warning in diagnosis.warnings()
    )


def test_noise_gated_speech_gets_no_noise_warnings() -> None:
    samples = np.concatenate((np.zeros(RATE * 2, dtype=np.float32), _sine()))
    diagnosis = diagnose(samples, RATE, ArrivalStats())
    assert not [w for w in diagnosis.warnings() if "noise" in w]
    assert "noise floor n/a, SNR n/a" in diagnosis.level_line()
    assert diagnosis.tag().startswith("gated_")
