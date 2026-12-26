"""PCM byte buffer -> normalised float32 mono samples.

Home Assistant's Assist pipeline sends 16 kHz, 16-bit, mono PCM over Wyoming,
but the protocol allows 32-bit samples and multiple channels, so both are
handled here.  sherpa-onnx's ``accept_waveform(sample_rate, samples)``
resamples internally, so the true sample rate is passed through untouched;
engines that only accept 16 kHz (transcribe.cpp) use :func:`resample`.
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


def _low_pass(samples: np.ndarray, rate: int, target_rate: int) -> np.ndarray:
    """Windowed-sinc FIR low-pass at the target's Nyquist frequency.

    Without it, content above 8 kHz folds back into the passband when
    downsampling.  The tap count grows with the ratio so the transition band
    stays narrow in absolute frequency; cost is O(n) with a small constant.
    """
    ratio = rate / target_rate
    taps = int(32 * ratio) | 1
    taps = max(taps, 33)
    centre = (taps - 1) / 2.0
    index = np.arange(taps, dtype=np.float64) - centre
    # Below the target's Nyquist (7.2 kHz for 16 kHz), so the filter's slope is
    # mostly over before 8 kHz.
    cutoff = 0.45 * target_rate / rate  # cycles per input sample
    kernel = 2.0 * cutoff * np.sinc(2.0 * cutoff * index)
    window = np.blackman(taps)
    kernel *= window
    kernel /= kernel.sum()
    return np.convolve(samples, kernel.astype(np.float32), mode="same")


def resample(samples: np.ndarray, rate: int, target_rate: int = 16000) -> np.ndarray:
    """Resample float32 mono audio to ``target_rate``.

    Downsampling low-passes first (windowed sinc) so content above the target's
    Nyquist frequency cannot alias; upsampling interpolates directly.

    Args:
        samples: 1-D float32 mono samples.
        rate: Sample rate of ``samples`` in Hz; must be positive.
        target_rate: Desired sample rate in Hz; must be positive.

    Returns:
        Contiguous float32 samples ``round(len(samples) * target_rate / rate)``
        long.

    Raises:
        ValueError: If either rate is not positive.
    """
    if rate <= 0:
        raise ValueError(f"sample rate must be positive, got {rate}")
    if target_rate <= 0:
        raise ValueError(f"target sample rate must be positive, got {target_rate}")
    audio = np.ascontiguousarray(samples, dtype=np.float32)
    if audio.size == 0 or rate == target_rate:
        return audio
    filtered = _low_pass(audio, rate, target_rate) if target_rate < rate else audio
    out_len = int(round(filtered.size * target_rate / rate))
    if out_len <= 0:
        return np.zeros(0, dtype=np.float32)
    step = rate / target_rate
    positions = np.arange(out_len, dtype=np.float64) * step
    positions = np.minimum(positions, filtered.size - 1)
    out = np.interp(positions, np.arange(filtered.size, dtype=np.float64), filtered)
    return np.ascontiguousarray(out, dtype=np.float32)
