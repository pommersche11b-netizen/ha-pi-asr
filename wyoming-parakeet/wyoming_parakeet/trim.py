"""Trim silence around the detected speech before the batch decode.

Only called when the server-side VAD saw the end of speech.  The pads keep
words that start or stop just outside the VAD threshold, and the audibility
check keeps quieter speech the detector may have missed.  Everything inside
the kept range is left untouched and nothing is padded with zeros.
"""

from __future__ import annotations

import numpy as np

FRAME_SECONDS = 0.02
HEAD_PAD_SECONDS = 0.5
TAIL_PAD_SECONDS = 0.3
MIN_KEPT_SECONDS = 1.0

#: A frame is audible above the noise floor, above the absolute floor, or it
#: carries a meaningful fraction of the speech level.
_AUDIBLE_FLOOR = 10 ** (-60 / 20)
_NOISE_FACTOR = 3.0
_SPEECH_FACTOR = 0.03


def trim_silence(
    samples: np.ndarray,
    rate: int,
    speech_start: float | None = None,
    speech_end: float | None = None,
) -> tuple[int, int]:
    """Return the ``(start, end)`` sample range worth decoding.

    ``speech_start`` and ``speech_end`` are positions in samples of ``samples``
    at ``rate``.  Without a detected stop the full range is returned.
    """
    total = int(len(samples))
    if speech_start is None or speech_end is None or rate <= 0 or total == 0:
        return 0, total
    min_kept = int(MIN_KEPT_SECONDS * rate)
    if total <= min_kept:
        return 0, total

    head_pad = int(HEAD_PAD_SECONDS * rate)
    tail_pad = int(TAIL_PAD_SECONDS * rate)
    start = min(max(int(round(speech_start)) - head_pad, 0), total)
    end = min(max(int(round(speech_end)) + tail_pad, 0), total)
    if end < start:
        end = start

    frame = max(int(rate * FRAME_SECONDS), 1)
    count = total // frame
    if count:
        frames = samples[: count * frame].astype(np.float64).reshape(count, frame)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        # Digital silence counts as "no noise" here.  Judging only non-zero frames
        # would, on a noise-gated device, measure the speech itself as noise and
        # hide soft words from the check below.  The frames outside the detected
        # speech do the same job for a command that fills nearly the whole buffer.
        noise = float(np.percentile(rms, 10))
        outside = np.concatenate((rms[: start // frame], rms[end // frame :]))
        if outside.size:
            noise = min(noise, float(np.percentile(outside, 10)))
        speech = float(np.percentile(rms, 90))
        threshold = max(_AUDIBLE_FLOOR, _NOISE_FACTOR * noise, _SPEECH_FACTOR * speech)
        audible = rms > threshold

        # Head: frames that overlap the part being cut (start..); keep the
        # first audible one plus the head pad before it.
        head_frames = np.flatnonzero(audible[: (start + frame - 1) // frame])
        if head_frames.size:
            first = int(head_frames[0])
            start = min(start, max(first * frame - head_pad, 0))

        # Tail: frames that overlap the part being cut (from ``end`` onward);
        # keep the last audible one plus the tail pad after it.
        tail_start_frame = min(end // frame, count)
        tail_frames = np.flatnonzero(audible[tail_start_frame:])
        if tail_frames.size:
            last = tail_start_frame + int(tail_frames[-1])
            frame_end = min((last + 1) * frame, total)
            end = max(end, min(frame_end + tail_pad, total))

    if end - start < min_kept:
        end = min(total, start + min_kept)
        if end - start < min_kept:
            start = max(end - min_kept, 0)
    return start, end
