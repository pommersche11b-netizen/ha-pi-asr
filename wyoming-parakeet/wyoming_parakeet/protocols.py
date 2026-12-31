"""Shared interfaces between the Wyoming handler and the model layer.

Both ``handler.py`` and ``models.py`` import from here so neither module has to
depend on the other's implementation details.  Anything that can turn float32
mono samples into text satisfies :class:`Transcriber`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Transcriber(Protocol):
    """A batch speech-to-text engine.

    ``samples`` is float32 mono PCM normalised to [-1.0, 1.0]; ``rate`` is the
    real sample rate in Hz (the engine resamples if it needs to).  Implementations
    must be safe to call from a worker thread, and are serialised by the caller's
    lock, so they need no internal locking.  ``language`` is the pipeline's
    language code; engines that detect the language themselves ignore it.
    """

    def transcribe(
        self, samples: np.ndarray, rate: int, language: str | None = None
    ) -> str:
        """Return the transcript for ``samples``; empty string if there is none."""
        ...

    # Optional capability: a transcriber that also has a callable ``cancel()``
    # (currently only the transcribe.cpp GGUF models) supports early decode.
    # ``cancel()`` is safe to call from another thread while ``transcribe()``
    # runs, and makes that call raise ``transcribe_cpp.errors.Aborted``.
    #
    # Optional capability: a transcriber that also has a callable ``prepare()``
    # gets it called once when a valid ``audio-start`` arrives, before speech is
    # buffered (the GGUF models read evicted pages back into memory while the
    # user speaks).  It must return quickly and must not raise.


class StreamSession(Protocol):
    """An utterance decoded while it arrives (streaming models only).

    A transcriber that streams also has ``start_stream() -> StreamSession``;
    the handler feeds each chunk with ``accept`` and calls ``finish`` once at
    the end of speech.  Same threading rules as :class:`Transcriber`.
    """

    def accept(self, samples: np.ndarray, rate: int) -> None: ...

    def finish(self) -> str: ...
