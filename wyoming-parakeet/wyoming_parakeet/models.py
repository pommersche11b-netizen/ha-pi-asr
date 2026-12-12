"""Model variants, file discovery and the sherpa-onnx recognizer wrapper.

The four supported variants are int8 and fp32 exports of NVIDIA Parakeet
TDT-CTC 110M, in transducer (TDT) and CTC flavours.  Files are located by glob
so fp32 and int8 archives, whose internal names differ only by the ``.int8``
infix, need no hardcoded paths.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx

from .protocols import Transcriber

_LOGGER = logging.getLogger(__name__)

_RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"


@dataclass(frozen=True)
class Variant:
    """One downloadable model configuration."""

    key: str
    archive: str
    sha256: str
    size_bytes: int
    kind: str  # "transducer" or "ctc"

    @property
    def url(self) -> str:
        return f"{_RELEASE_BASE}/{self.archive}"

    @property
    def stem(self) -> str:
        return self.archive.removesuffix(".tar.bz2")

    @property
    def is_int8(self) -> bool:
        return "int8" in self.key


VARIANTS: dict[str, Variant] = {
    "tdt-int8": Variant(
        key="tdt-int8",
        archive="sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8.tar.bz2",
        sha256="f628312e9fdf8686374cb01a69425c41732529d540860311f16f37cbc32cfe9b",
        size_bytes=108035095,
        kind="transducer",
    ),
    "ctc-int8": Variant(
        key="ctc-int8",
        archive="sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8.tar.bz2",
        sha256="17f945007b52ccd8b7200ffc7c5652e9e8e961dfdf479cefcabd06cf5703630b",
        size_bytes=104337827,
        kind="ctc",
    ),
    "tdt-fp32": Variant(
        key="tdt-fp32",
        archive="sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000.tar.bz2",
        sha256="20358a9587ce150a87afd7aa4984ee7aebb1e35c154fc38a6639a3ed9b6adbb6",
        size_bytes=475_000_000,
        kind="transducer",
    ),
    "ctc-fp32": Variant(
        key="ctc-fp32",
        archive="sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000.tar.bz2",
        sha256="c3305c7f9ca024ede34c091dba69a2970152553af49c68035f72a942bbfbe645",
        size_bytes=455_000_000,
        kind="ctc",
    ),
}

DEFAULT_VARIANT = "tdt-int8"


def get_variant(variant: str) -> Variant:
    """Look up a variant, raising ``ValueError`` for an unknown key."""
    try:
        return VARIANTS[variant]
    except KeyError:
        raise ValueError(
            f"unknown variant {variant!r}; choose from {', '.join(VARIANTS)}"
        ) from None


def model_path(model_dir: Path, variant: str) -> Path:
    """Directory the variant's archive is extracted into."""
    return Path(model_dir) / get_variant(variant).stem


def model_display_name(variant: str) -> str:
    """Name shown to Home Assistant in the Wyoming ``info`` event."""
    get_variant(variant)
    return f"parakeet-tdt_ctc-110m-{variant}"


def _pick(directory: Path, stem: str, *, int8: bool) -> Path:
    """Find ``<stem>*.onnx`` in ``directory``, preferring the int8 or fp32 file."""
    candidates = sorted(directory.glob(f"{stem}*.onnx"))
    if not candidates:
        raise FileNotFoundError(f"no {stem}*.onnx in {directory}")

    if int8:
        preferred = [p for p in candidates if ".int8." in p.name]
    else:
        preferred = [p for p in candidates if ".int8." not in p.name]

    return (preferred or candidates)[0]


class ParakeetTranscriber:
    """Thin wrapper around ``sherpa_onnx.OfflineRecognizer``.

    Stateless per call apart from the recognizer itself, so it is safe to call
    from a worker thread.  Callers serialise concurrent decodes; sherpa's
    recognizer is not documented as thread-safe.
    """

    def __init__(self, recognizer: sherpa_onnx.OfflineRecognizer, variant: str) -> None:
        self._recognizer = recognizer
        self._variant = variant

    @property
    def variant(self) -> str:
        return self._variant

    def transcribe(self, samples: np.ndarray, rate: int) -> str:
        if samples.size == 0:
            return ""

        stream = self._recognizer.create_stream()
        stream.accept_waveform(rate, samples)
        self._recognizer.decode_stream(stream)
        return (stream.result.text or "").strip()


def load_recognizer(path: Path, variant: str, num_threads: int = 4) -> Transcriber:
    """Build a recognizer for ``variant`` from the extracted directory ``path``."""
    spec = get_variant(variant)
    directory = Path(path)
    tokens = directory / "tokens.txt"
    if not tokens.is_file():
        raise FileNotFoundError(f"missing tokens file: {tokens}")

    if spec.kind == "transducer":
        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(_pick(directory, "encoder", int8=spec.is_int8)),
            decoder=str(_pick(directory, "decoder", int8=spec.is_int8)),
            joiner=str(_pick(directory, "joiner", int8=spec.is_int8)),
            tokens=str(tokens),
            num_threads=num_threads,
            model_type="nemo_transducer",
            decoding_method="greedy_search",
        )
    else:
        recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(_pick(directory, "model", int8=spec.is_int8)),
            tokens=str(tokens),
            num_threads=num_threads,
        )

    _LOGGER.info(
        "loaded %s recognizer from %s (%d threads)", variant, directory, num_threads
    )
    return ParakeetTranscriber(recognizer, variant)
