"""PCM conversion units: widths, downmix, partial frames, bad input."""

from __future__ import annotations

import numpy as np
import pytest

from wyoming_parakeet.audio import pcm_to_float32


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
