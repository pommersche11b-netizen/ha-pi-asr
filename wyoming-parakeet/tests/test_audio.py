"""PCM conversion units: widths, downmix, partial frames, bad input."""

from __future__ import annotations

import numpy as np
import pytest

from wyoming_parakeet.audio import pcm_to_float32, resample


def _i16(*values: int) -> bytes:
    return np.array(values, dtype=np.int16).tobytes()


def _i32(*values: int) -> bytes:
    return np.array(values, dtype=np.int32).tobytes()


def test_int16_scaling() -> None:
    samples = pcm_to_float32(_i16(0, 16384, -32768, 32767), 2, 1)
    assert samples.dtype == np.float32
    np.testing.assert_allclose(
        samples, [0.0, 0.5, -1.0, 32767 / 32768.0], rtol=0, atol=1e-7
    )


def test_int32_scaling() -> None:
    samples = pcm_to_float32(_i32(0, 1073741824, -2147483648), 4, 1)
    np.testing.assert_allclose(samples, [0.0, 0.5, -1.0], rtol=0, atol=1e-7)


def test_stereo_downmix_single_frame() -> None:
    # L = +1.0, R = -1.0  ->  mean 0.0
    samples = pcm_to_float32(_i16(32767, -32768), 2, 2)
    assert samples.shape == (1,)
    np.testing.assert_allclose(samples, [0.0], atol=1e-4)


def test_stereo_downmix_three_frames() -> None:
    pcm = _i16(
        16384,
        16384,  # 0.5, 0.5
        -32768,
        0,  # -1.0, 0.0
        0,
        -16384,  # 0.0, -0.5
    )
    samples = pcm_to_float32(pcm, 2, 2)
    np.testing.assert_allclose(samples, [0.5, -0.5, -0.25], atol=1e-6)


def test_odd_byte_count_trimmed_mono() -> None:
    pcm = _i16(16384, -16384) + b"\x01"  # 4 bytes + 1 stray byte
    samples = pcm_to_float32(pcm, 2, 1)
    assert samples.shape == (2,)
    np.testing.assert_allclose(samples, [0.5, -0.5], atol=1e-6)


def test_partial_frame_trimmed_stereo() -> None:
    # 10 bytes at width 2 / 2 channels = 2 whole frames + 2 stray bytes
    pcm = _i16(32767, 32767, -32768, -32768, 5) + b"\x00"
    samples = pcm_to_float32(pcm, 2, 2)
    assert samples.shape == (2,)
    np.testing.assert_allclose(samples, [1.0, -1.0], atol=1e-4)


def test_empty_input_returns_empty_array() -> None:
    samples = pcm_to_float32(b"", 2, 1)
    assert samples.shape == (0,)
    assert samples.dtype == np.float32


def test_shorter_than_one_frame_returns_empty_array() -> None:
    samples = pcm_to_float32(b"\x01\x02\x03", 2, 2)
    assert samples.shape == (0,)


@pytest.mark.parametrize("width", [1, 3, 8])
def test_unsupported_width_raises(width: int) -> None:
    with pytest.raises(ValueError, match="width"):
        pcm_to_float32(b"\x00\x00\x00\x00\x00\x00\x00\x00", width, 1)


def test_zero_channels_raises() -> None:
    with pytest.raises(ValueError, match="channels"):
        pcm_to_float32(b"\x00\x00", 2, 0)


def test_output_is_contiguous_float32_for_stereo() -> None:
    pcm = _i16(*([100, -100] * 50))
    samples = pcm_to_float32(pcm, 2, 2)
    assert samples.dtype == np.float32
    assert samples.flags["C_CONTIGUOUS"]
    assert samples.shape == (50,)


def test_one_second_of_audio_has_expected_length() -> None:
    pcm = np.zeros(16000, dtype=np.int16).tobytes()
    samples = pcm_to_float32(pcm, 2, 1)
    assert samples.shape == (16000,)


def test_input_bytes_are_not_mutated() -> None:
    pcm = _i16(1, 2, 3, 4)
    original = bytes(pcm)
    pcm_to_float32(pcm, 2, 1)
    assert pcm == original


# ------------------------------------------------------------------- resampling


def _tone(freq: float, rate: int, seconds: float = 0.25) -> np.ndarray:
    t = np.arange(int(rate * seconds), dtype=np.float64) / rate
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


@pytest.mark.parametrize("rate", [48000, 44100, 32000])
def test_resample_keeps_a_voice_band_tone(rate: int) -> None:
    tone = _tone(1000.0, rate)
    out = resample(tone, rate)
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"]
    body = out[800:-800]  # skip FIR edge transients
    assert _rms(body) == pytest.approx(_rms(tone), rel=0.05)
    crossings = int(np.sum(np.diff(np.signbit(body))))
    assert crossings == pytest.approx(2 * 1000 * len(body) / 16000, rel=0.05)


@pytest.mark.parametrize("rate", [48000, 44100])
@pytest.mark.parametrize("freq", [10000.0, 11000.0])
def test_resample_removes_a_tone_above_8k(rate: int, freq: float) -> None:
    tone = _tone(freq, rate)
    out = resample(tone, rate)
    body = out[800:-800]
    assert _rms(body) < 0.01 * _rms(tone)


def test_resample_upsampling_keeps_length_and_tone() -> None:
    tone = _tone(440.0, 8000)
    out = resample(tone, 8000)
    assert out.shape == (4000,)
    body = out[100:-100]
    assert _rms(body) == pytest.approx(_rms(tone), rel=0.1)


@pytest.mark.parametrize(
    ("rate", "count", "expected"),
    [
        (48000, 48000, 16000),
        (44100, 44100, 16000),
        (32000, 1000, 500),
        (8000, 8000, 16000),
        (16000, 640, 640),
    ],
)
def test_resample_output_length(rate: int, count: int, expected: int) -> None:
    out = resample(np.zeros(count, dtype=np.float32), rate)
    assert out.shape == (expected,)
    assert out.dtype == np.float32


def test_resample_passthrough_at_16k_returns_the_same_samples() -> None:
    samples = np.arange(32, dtype=np.float32) / 32.0
    out = resample(samples, 16000)
    assert out.dtype == np.float32 and out.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(out, samples)


def test_resample_empty_audio_returns_empty() -> None:
    out = resample(np.zeros(0, dtype=np.float32), 48000)
    assert out.shape == (0,) and out.dtype == np.float32


def test_resample_rejects_non_positive_rates() -> None:
    samples = np.zeros(64, dtype=np.float32)
    with pytest.raises(ValueError, match="sample rate"):
        resample(samples, 0)
    with pytest.raises(ValueError, match="sample rate"):
        resample(samples, 16000, 0)
