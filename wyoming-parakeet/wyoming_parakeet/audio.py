"""PCM byte buffer -> normalised float32 mono samples.

Home Assistant's Assist pipeline sends 16 kHz, 16-bit, mono PCM over Wyoming,
but the protocol allows 32-bit samples and multiple channels, so both are
handled here.  Resampling is *not* done here: sherpa-onnx's
``accept_waveform(sample_rate, samples)`` resamples internally, so the true
sample rate is passed through untouched.
"""

from __future__ import annotations

import numpy as np

#: Divisor that maps a signed integer sample of the given width to [-1.0, 1.0).
_SCALES = {
    2: (np.int16, 1.0 / 32768.0),
    4: (np.int32, 1.0 / 2147483648.0),
}


def pcm_to_float32(pcm: bytes, width: int, channels: int) -> np.ndarray:
    """Convert interleaved little-endian PCM to float32 mono.

    Args:
        pcm: Raw PCM bytes, interleaved by frame if ``channels > 1``.
        width: Bytes per sample; only 2 (int16) and 4 (int32) are supported.
        channels: Channel count; ``> 1`` is downmixed by averaging.

    Returns:
        A contiguous float32 array in [-1.0, 1.0).  A trailing partial frame
        (fewer bytes than one whole sample frame) is trimmed.

    Raises:
        ValueError: If ``width`` is not 2 or 4, or ``channels`` is not positive.
    """
    if channels < 1:
        raise ValueError(f"channels must be >= 1, got {channels}")

    try:
        dtype, scale = _SCALES[width]
    except KeyError:
        raise ValueError(
            f"unsupported sample width: {width} (expected 2 or 4)"
        ) from None

    frame_bytes = width * channels
    usable = len(pcm) - (len(pcm) % frame_bytes)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)

    samples = np.frombuffer(pcm[:usable], dtype=dtype).astype(np.float32) * scale

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    return np.ascontiguousarray(samples, dtype=np.float32)
