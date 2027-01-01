"""Model variants, file discovery and the sherpa-onnx recognizer wrapper.

Variants are sherpa-onnx exports of NVIDIA NeMo models: Parakeet TDT-CTC 110M
(English, transducer or CTC head), Parakeet TDT 0.6B v3 (25 European languages),
Canary 180M Flash (en/de/es/fr) and Cohere Transcribe 2.0 (Nano, 14 languages,
and the larger 2B model).  TinyASR is a Rust library called through its C API.
Files are located by glob so fp32 and int8 archives, whose internal names
differ only by the ``.int8`` infix, need no hardcoded paths.  The Cohere
variants are plain Hugging Face file sets, pinned to one commit; the GGUF
variants run through transcribe.cpp instead of sherpa-onnx.
"""

from __future__ import annotations

import importlib
import logging
import os
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx

from .audio import resample
from .commands import fix_command
from .protocols import Transcriber
from .readback import ReadBack
from .words import FORBIDDEN_CHARACTERS, Snapshot, WordStore

_LOGGER = logging.getLogger(__name__)

_RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"


@dataclass(frozen=True)
class ModelFile:
    """One file of a model that is published as a set of files, not an archive.

    If ``gz_size_bytes`` is non-zero the download is ``<name>.gz`` (checked
    against ``sha256`` and ``gz_size_bytes``) and is unpacked to ``name`` with
    the unpacked size ``size_bytes``.
    """

    name: str
    sha256: str
    size_bytes: int
    gz_size_bytes: int = 0

    @property
    def download_name(self) -> str:
        return f"{self.name}.gz" if self.gz_size_bytes else self.name

    @property
    def download_size_bytes(self) -> int:
        return self.gz_size_bytes or self.size_bytes


_CC_BY_4 = "https://creativecommons.org/licenses/by/4.0/legalcode"


@dataclass(frozen=True, kw_only=True)
class Variant:
    """One downloadable model configuration.

    A model is either one ``.tar.bz2`` archive (``archive`` and ``sha256``) or a
    set of ``files`` fetched from ``files_url`` into the directory ``directory``.
    """

    key: str
    archive: str = ""
    sha256: str = ""
    size_bytes: int
    # "transducer", "ctc", "canary", "cohere", "cohere-gguf" or "streaming"
    kind: str
    files: tuple[ModelFile, ...] = ()
    files_url: str = ""  # base URL of ``files``; pin it to an immutable revision
    directory: str = ""  # install directory name for ``files``
    model_name: str = "parakeet-tdt_ctc-110m"
    model_url: str = "https://huggingface.co/nvidia/parakeet-tdt_ctc-110m"
    model_version: str = "36000"
    languages: tuple[str, ...] = ("en",)
    display_name: str = ""  # defaults to "<model_name>-<key>"
    vendor: str = "NVIDIA"  # model author, shown as the Wyoming attribution
    license: str = "CC-BY-4.0"
    license_url: str = _CC_BY_4
    notice_url: str = ""  # a NOTICE file, where the model ships one

    @property
    def url(self) -> str:
        return f"{_RELEASE_BASE}/{self.archive}"

    @property
    def stem(self) -> str:
        return self.directory or self.archive.removesuffix(".tar.bz2")

    @property
    def is_int8(self) -> bool:
        return "int8" in self.key


_COHERE_BASE = "https://huggingface.co/Sporer"
_COHERE_LICENSE_BASE = (
    f"{_COHERE_BASE}/sherpa-onnx-cohere-transcribe-2.0-nano-int8"
    "/blob/9bff1a1247b6d156ed361deecbebbc644faeba79"
)

_COHERE_TOKENS = ModelFile(
    "tokens.txt",
    "21ab6cd6f8e45f78021764f2e904e66434ff3a82508463a7f0a218eada320899",
    207432,
)

# Cohere models are told the language and have no automatic detection.  The
# order puts English first, the fallback for an unsupported pipeline language.
_COHERE_LANGUAGES = (
    "en", "de", "fr", "es", "it", "pt", "nl", "pl", "el", "ar", "ja", "zh", "ko", "vi",
)  # fmt: skip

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
    "parakeet-v3-int8": Variant(
        key="parakeet-v3-int8",
        archive="sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
        sha256="1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9",
        size_bytes=487211443,
        kind="transducer",
        model_name="parakeet-tdt-0.6b-v3",
        model_url="https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3",
        model_version="v3",
        display_name="parakeet-tdt-0.6b-v3-int8",
        # The model detects the spoken language itself.
        languages=(
            "en",
            "bg",
            "hr",
            "cs",
            "da",
            "nl",
            "et",
            "fi",
            "fr",
            "de",
            "el",
            "hu",
            "it",
            "lv",
            "lt",
            "mt",
            "pl",
            "pt",
            "ro",
            "sk",
            "sl",
            "es",
            "sv",
            "ru",
            "uk",
        ),  # fmt: skip
    ),
    "canary-int8": Variant(
        key="canary-int8",
        archive="sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8.tar.bz2",
        sha256="7a38ed8b13f014ad632b09ff8d22e0c6f1359dd046af9235d281dfae841b9ab9",
        size_bytes=153692328,
        kind="canary",
        model_name="canary-180m-flash",
        model_url="https://huggingface.co/nvidia/canary-180m-flash",
        model_version="flash",
        display_name="canary-180m-flash-int8",
        # Canary must be told the spoken language; it comes from the pipeline.
        languages=("en", "de", "es", "fr"),
    ),
    "nemotron-int8": Variant(
        key="nemotron-int8",
        archive=(
            "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2"
        ),
        sha256="78e2b79fcf7271553a74402a76b771b09ea40117a39566a79f52235b23db6358",
        size_bytes=463945051,
        kind="streaming",
        model_name="nemotron-speech-streaming-en-0.6b",
        model_url="https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b",
        model_version="560ms",
        display_name="nemotron-speech-streaming-en-0.6b-int8",
        license="NVIDIA Open Model License",
        license_url=(
            "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/"
        ),
    ),
    "cohere-nano-int8": Variant(
        key="cohere-nano-int8",
        size_bytes=517_952_194,
        kind="cohere",
        directory="sherpa-onnx-cohere-transcribe-2.0-nano-int8",
        files_url=(
            f"{_COHERE_BASE}/sherpa-onnx-cohere-transcribe-2.0-nano-int8"
            "/resolve/9bff1a1247b6d156ed361deecbebbc644faeba79"
        ),
        files=(
            ModelFile(
                "encoder.onnx",
                "c4ef6ee9a3f15c99b3ee709de848e1336fc1cc4d64480ab2edae7abecf9bf76c",
                2434985,
            ),
            ModelFile(
                "encoder.onnx.data",
                "3598ea22525ec29c7a4f59b13833fd98c68efb9df9cb84702de1c848307ddece",
                371791872,
            ),
            ModelFile(
                "decoder.onnx",
                "0550d6079c2e8e8dcf459efc915d31592a711d627bf4e480d1ae7bb74d160a4f",
                452998,
            ),
            ModelFile(
                "decoder.onnx.data",
                "edcf36a57a2e885e1c1b0af3748481a068bc768226ec23b06d9307e14482a866",
                143052800,
            ),
            _COHERE_TOKENS,
            # Apache-2.0 asks that the licence and notice travel with the weights.
            ModelFile(
                "LICENSE",
                "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
                11358,
            ),
            ModelFile(
                "NOTICE.md",
                "032d6b7202b96d6f708662346551715ecb09d52557b560efaf6a09ece9ff9701",
                749,
            ),
        ),
        model_name="cohere-transcribe-2.0-nano",
        model_url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano",
        model_version="2.0-int8",
        display_name="cohere-transcribe-2.0-nano-int8",
        languages=_COHERE_LANGUAGES,
        vendor="Cohere Labs",
        license="Apache-2.0",
        license_url=f"{_COHERE_LICENSE_BASE}/LICENSE",
        notice_url=f"{_COHERE_LICENSE_BASE}/NOTICE.md",
    ),
    "cohere-nano-q4km": Variant(
        key="cohere-nano-q4km",
        size_bytes=334_728_224,
        kind="cohere-gguf",
        directory="cohere-transcribe-2.0-nano-q4km",
        files_url=(
            "https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf"
            "/resolve/e964315c3683c5c767418452ccce0819f455ac11"
        ),
        files=(
            ModelFile(
                "cohere-transcribe-2.0-nano-Q4_K_M.gguf",
                "96685bb54510d43e6cd7c729d02931a232466721cc4de3cec5d5d4f3438bcf81",
                334_728_224,
            ),
        ),
        model_name="cohere-transcribe-2.0-nano",
        model_url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano",
        model_version="2.0-q4km",
        display_name="cohere-transcribe-2.0-nano-q4km",
        languages=_COHERE_LANGUAGES,
        vendor="Cohere Labs",
        license="Apache-2.0",
        license_url=(
            "https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf"
            "/blob/e964315c3683c5c767418452ccce0819f455ac11/README.md"
        ),
    ),
    "cohere-nano-q4ks": Variant(
        key="cohere-nano-q4ks",
        size_bytes=306_941_152,
        kind="cohere-gguf",
        directory="cohere-transcribe-2.0-nano-q4ks",
        files_url=(
            "https://huggingface.co/stridell/"
            "cohere-transcribe-2.0-nano-calibrated-GGUF"
            "/resolve/d2566ed5d4be81ac640858cef226563ffde21699"
        ),
        files=(
            ModelFile(
                "cohere-transcribe-2.0-nano-CQ-Q4_K_S.gguf",
                "313e318518b87aedc84b333bf2ef326ca36b6e8e4a86faf4ca325070dcaf2ad7",
                306_941_152,
            ),
        ),
        model_name="cohere-transcribe-2.0-nano",
        model_url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano",
        model_version="2.0-q4ks",
        display_name="cohere-transcribe-2.0-nano-q4ks",
        languages=_COHERE_LANGUAGES,
        vendor="Cohere Labs",
        license="Apache-2.0",
        license_url=(
            "https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated"
            "-GGUF/blob/d2566ed5d4be81ac640858cef226563ffde21699/README.md"
        ),
    ),
    "cohere-nano-q3km": Variant(
        key="cohere-nano-q3km",
        size_bytes=279_326_944,
        kind="cohere-gguf",
        directory="cohere-transcribe-2.0-nano-q3km",
        files_url=(
            "https://huggingface.co/stridell/"
            "cohere-transcribe-2.0-nano-calibrated-GGUF"
            "/resolve/d2566ed5d4be81ac640858cef226563ffde21699"
        ),
        files=(
            ModelFile(
                "cohere-transcribe-2.0-nano-CQ-Q3_K_M.gguf",
                "dec5c6e6d44b960278f8b23dd3bcf5c06e6dff47c14401f09bcd1ac496f0b861",
                279_326_944,
            ),
        ),
        model_name="cohere-transcribe-2.0-nano",
        model_url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano",
        model_version="2.0-q3km",
        display_name="cohere-transcribe-2.0-nano-q3km",
        languages=_COHERE_LANGUAGES,
        vendor="Cohere Labs",
        license="Apache-2.0",
        license_url=(
            "https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated"
            "-GGUF/blob/d2566ed5d4be81ac640858cef226563ffde21699/README.md"
        ),
    ),
    "cohere-nano-q3ks": Variant(
        key="cohere-nano-q3ks",
        size_bytes=251_705_568,
        kind="cohere-gguf",
        directory="cohere-transcribe-2.0-nano-q3ks",
        files_url=(
            "https://huggingface.co/stridell/"
            "cohere-transcribe-2.0-nano-calibrated-GGUF"
            "/resolve/d2566ed5d4be81ac640858cef226563ffde21699"
        ),
        files=(
            ModelFile(
                "cohere-transcribe-2.0-nano-CQ-Q3_K_S.gguf",
                "c3d188669ba08e9f854baca96e6bcae585f9ae9a21e46c25ce2e06571e6eba35",
                251_705_568,
            ),
        ),
        model_name="cohere-transcribe-2.0-nano",
        model_url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano",
        model_version="2.0-q3ks",
        display_name="cohere-transcribe-2.0-nano-q3ks",
        languages=_COHERE_LANGUAGES,
        vendor="Cohere Labs",
        license="Apache-2.0",
        license_url=(
            "https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated"
            "-GGUF/blob/d2566ed5d4be81ac640858cef226563ffde21699/README.md"
        ),
    ),
    "cohere-nano-q2k": Variant(
        key="cohere-nano-q2k",
        size_bytes=224_096_992,
        kind="cohere-gguf",
        directory="cohere-transcribe-2.0-nano-q2k",
        files_url=(
            "https://huggingface.co/stridell/"
            "cohere-transcribe-2.0-nano-calibrated-GGUF"
            "/resolve/d2566ed5d4be81ac640858cef226563ffde21699"
        ),
        files=(
            ModelFile(
                "cohere-transcribe-2.0-nano-CQ-Q2_K.gguf",
                "0d8c46b05e0321e10c8805abc53010803f37bf75dba1dfd19db16dc98157dd36",
                224_096_992,
            ),
        ),
        model_name="cohere-transcribe-2.0-nano",
        model_url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano",
        model_version="2.0-q2k",
        display_name="cohere-transcribe-2.0-nano-q2k",
        languages=_COHERE_LANGUAGES,
        vendor="Cohere Labs",
        license="Apache-2.0",
        license_url=(
            "https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated"
            "-GGUF/blob/d2566ed5d4be81ac640858cef226563ffde21699/README.md"
        ),
    ),
    "cohere-2b-q4km": Variant(
        key="cohere-2b-q4km",
        size_bytes=1_404_711_296,
        kind="cohere-gguf",
        directory="cohere-transcribe-2.0-2b-q4km",
        files_url=(
            "https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf"
            "/resolve/c5ee570b152bafdede71a08da15a10526d889209"
        ),
        files=(
            ModelFile(
                "cohere-transcribe-2.0-Q4_K_M.gguf",
                "27ce7f9d9a69bf00353e8d69a17a4a79f070fad993a3e836ab76514589da8890",
                1_404_711_296,
            ),
        ),
        model_name="cohere-transcribe-2.0",
        model_url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0",
        model_version="2.0-q4km",
        display_name="cohere-transcribe-2.0-2b-q4km",
        languages=_COHERE_LANGUAGES,
        vendor="Cohere Labs",
        license="Apache-2.0",
        license_url=(
            "https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf"
            "/blob/c5ee570b152bafdede71a08da15a10526d889209/README.md"
        ),
    ),
    "tinyasr": Variant(
        key="tinyasr",
        size_bytes=99_814_230,
        kind="tinyasr",
        directory="tinyasr",
        files_url=(
            "https://huggingface.co/TelegramMessenger/TinyASR"
            "/resolve/688bb321efd4609a4ff1378647faba0a6ce4e48e/models"
        ),
        files=(
            ModelFile(
                "en-ru-uk.tzf",
                "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
                38_257_705,
                gz_size_bytes=33_400_935,
            ),
            ModelFile(
                "fr-de.tzf",
                "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226",
                37_013_290,
                gz_size_bytes=32_274_593,
            ),
            ModelFile(
                "en-es-it-pt.tzf",
                "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
                36_923_569,
                gz_size_bytes=32_201_841,
            ),
            ModelFile(
                "silero_vad.onnx",
                "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
                2_204_103,
                gz_size_bytes=1_936_861,
            ),
        ),
        model_name="tinyasr",
        model_url="https://huggingface.co/TelegramMessenger/TinyASR",
        model_version="82df8aaa",
        display_name="tinyasr",
        languages=("en", "de", "fr", "es", "it", "pt", "ru", "uk"),
        vendor="Telegram",
        license="Apache-2.0",
        license_url=(
            "https://github.com/dkaraush/tinyasr/blob/"
            "82df8aaa266baacd80f54f80459028dd24e55b31/LICENSE"
        ),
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
    spec = get_variant(variant)
    return spec.display_name or f"{spec.model_name}-{variant}"


def resolve_language(variant: str, requested: str | None) -> str:
    """Map a pipeline language (``de``, ``de-DE``, ``de_DE``) onto the variant's.

    Falls back to the variant's first language when the request is missing or
    unsupported.
    """
    languages = get_variant(variant).languages
    if requested:
        base = requested.replace("_", "-").split("-")[0].lower()
        if base in languages:
            return base
    return languages[0]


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


def _token_characters(tokens_path: Path) -> frozenset[str]:
    """Characters that exist as one-character tokens (bare or word-initial)."""
    chars: set[str] = set()
    with open(tokens_path, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            token, sep, _ = line.rpartition(" ")
            if not sep:
                continue
            if len(token) == 1:
                chars.add(token)
            elif len(token) == 2 and token[0] == "\u2581":
                chars.add(token[1])
    return frozenset(chars)


def _strip_accents(word: str) -> str:
    word = word.replace("ß", "ss").replace("ẞ", "SS")
    decomposed = unicodedata.normalize("NFD", word)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _encodable_form(word: str, chars: frozenset[str]) -> str | None:
    def ok(value: str) -> bool:
        # "/" and ":" are sherpa's own separators; one would break the whole list.
        return all(
            ch == " " or (ch in chars and ch not in FORBIDDEN_CHARACTERS)
            for ch in value
        )

    if ok(word):
        return word
    stripped = _strip_accents(word)
    if stripped != word and ok(stripped):
        return stripped
    return None


#: Measured: above these scores the model invents words from the list.
_BOOST_SCORES = {
    "transducer": {"low": 2.0, "normal": 3.0, "high": 4.0},
    "streaming": {"low": 1.0, "normal": 1.5, "high": 2.0},
}


@dataclass(frozen=True)
class BoostPlan:
    """Hotwords string for one snapshot plus the words left out."""

    hotwords: str
    unboosted: tuple[str, ...]


class WordBooster:
    """Builds and caches per-snapshot hotwords for one recognizer kind."""

    def __init__(self, kind: str, tokens_path: Path, *, enabled: bool = True) -> None:
        self.kind = kind
        self.enabled = enabled
        self._scores = _BOOST_SCORES.get(kind, {})
        self._chars = _token_characters(tokens_path) if enabled else frozenset()
        self._cache: tuple[Snapshot, BoostPlan] | None = None

    def plan(self, snapshot: Snapshot) -> BoostPlan:
        cached = self._cache
        if cached is not None and cached[0] is snapshot:
            return cached[1]
        plan = self._build(snapshot)
        self._cache = (snapshot, plan)
        return plan

    def _build(self, snapshot: Snapshot) -> BoostPlan:
        words = [entry.word for entry in snapshot.entries]
        if not self.enabled:
            return BoostPlan("", tuple(words))
        score = self._scores.get(snapshot.strength, self._scores.get("normal", 3.0))
        hot: list[str] = []
        left_out: list[str] = []
        for word in words:
            form = _encodable_form(word, self._chars)
            if form is None:
                left_out.append(word)
            else:
                hot.append(f"{form} :{score:.1f}")
        return BoostPlan("/".join(hot), tuple(left_out))


def _ensure_bpe_vocab(directory: Path, tokens: Path) -> Path:
    """Return the model's bpe.vocab, generating it from tokens.txt if absent."""
    target = directory / "bpe.vocab"
    if target.is_file():
        return target
    lines: list[str] = []
    with open(tokens, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            token, index = line.rsplit(" ", 1)
            lines.append(f"{token}\t{-int(index)}\n")
    fd, tmp_name = tempfile.mkstemp(prefix=".bpe-", suffix=".tmp", dir=str(directory))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.writelines(lines)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _commands_enabled(language: str | None, variant: str) -> bool:
    """Command fixes are for English, or for a variant that is English only."""
    try:
        if get_variant(variant).languages == ("en",):
            return True
    except ValueError:
        pass
    if language is None:
        return True
    lang = language.strip().lower().replace("_", "-")
    return lang == "en" or lang.startswith("en-")


def _apply_fixes(
    text: str,
    snapshot: Snapshot | None,
    language: str | None = None,
    variant: str = "",
) -> str:
    if snapshot is None or not text:
        return text
    fixed = text
    try:
        fixed = snapshot.corrector.fix(text)
    except Exception:  # noqa: BLE001 - never lose a transcript
        _LOGGER.exception("word list correction failed; using raw transcript")
        fixed = text
    if snapshot.commands and _commands_enabled(language, variant):
        try:
            fixed = fix_command(fixed)
        except Exception:  # noqa: BLE001 - never lose a transcript
            _LOGGER.exception("command fixes failed; using corrected transcript")
    if fixed != text:
        _LOGGER.info("word list: %r -> %r", text, fixed)
    return fixed


def word_list_state(words: WordStore | None) -> str:
    """Word list setting for the log: off, or on with what it does."""
    if words is None:
        return "word lists off"
    snapshot = words.snapshot
    booster = words.booster
    boosting = booster is not None and getattr(booster, "enabled", True)
    mode = f"strength {snapshot.strength}" if boosting else "fixes only"
    return f"word lists on ({len(snapshot.entries)} words, {mode})"


def _snapshot_of(words: WordStore | None) -> Snapshot | None:
    if words is None:
        return None
    try:
        return words.snapshot
    except Exception:  # noqa: BLE001 - word list failure must not lose audio
        _LOGGER.exception("word list snapshot unavailable; continuing without it")
        return None


def _stream_hotwords(words: WordStore | None, snapshot: Snapshot | None) -> str:
    if words is None or snapshot is None:
        return ""
    try:
        booster = words.booster
        if booster is None:
            return ""
        return booster.plan(snapshot).hotwords
    except Exception:  # noqa: BLE001 - boosting is optional
        _LOGGER.exception("word list hotwords failed; decoding without them")
        return ""


def _create_stream(recognizer, hotwords: str):
    if not hotwords:
        return recognizer.create_stream()
    try:
        return recognizer.create_stream(hotwords)
    except Exception:  # noqa: BLE001 - a bad word list must not lose audio
        _LOGGER.exception("creating a stream with hotwords failed; retrying without")
        return recognizer.create_stream()


class ParakeetTranscriber:
    """Thin wrapper around ``sherpa_onnx.OfflineRecognizer``.

    Stateless per call apart from the recognizer itself, so it is safe to call
    from a worker thread.  Callers serialise concurrent decodes; sherpa's
    recognizer is not documented as thread-safe.
    """

    def __init__(
        self,
        recognizer: sherpa_onnx.OfflineRecognizer,
        variant: str,
        words: WordStore | None = None,
    ) -> None:
        self._recognizer = recognizer
        self._variant = variant
        self._words = words

    @property
    def variant(self) -> str:
        return self._variant

    @property
    def word_state(self) -> str:
        return word_list_state(self._words)

    def transcribe(
        self, samples: np.ndarray, rate: int, language: str | None = None
    ) -> str:
        if samples.size == 0:
            return ""

        snapshot = _snapshot_of(self._words)
        hotwords = _stream_hotwords(self._words, snapshot)
        stream = _create_stream(self._recognizer, hotwords)
        stream.accept_waveform(rate, samples)
        self._recognizer.decode_stream(stream)
        text = (stream.result.text or "").strip()
        return _apply_fixes(text, snapshot, language, self._variant)


class CanaryTranscriber(ParakeetTranscriber):
    """Canary needs the source language up front; switch it per request."""

    def __init__(
        self,
        recognizer: sherpa_onnx.OfflineRecognizer,
        variant: str,
        words: WordStore | None = None,
    ) -> None:
        super().__init__(recognizer, variant, words)
        self._language = get_variant(variant).languages[0]

    def transcribe(
        self, samples: np.ndarray, rate: int, language: str | None = None
    ) -> str:
        wanted = resolve_language(self._variant, language)
        if wanted != self._language:
            config = self._recognizer.config
            config.model_config.canary.src_lang = wanted
            config.model_config.canary.tgt_lang = wanted
            self._recognizer.recognizer.set_config(config)
            self._language = wanted
        return super().transcribe(samples, rate, wanted)


class CohereTranscriber(ParakeetTranscriber):
    """Cohere Transcribe takes the language per stream and handles ~35 s per call.

    Longer audio would silently lose its tail, so it is decoded in pieces.
    """

    #: Seconds per decode call; the model's own limit is about 35 s.
    CHUNK_SECONDS = 30.0

    def transcribe(
        self, samples: np.ndarray, rate: int, language: str | None = None
    ) -> str:
        if samples.size == 0:
            return ""
        if rate <= 0:
            raise ValueError(f"sample rate must be positive, got {rate}")

        snapshot = _snapshot_of(self._words)
        # sherpa-onnx 2.0.4 ignores set_config() for this model; the language is
        # only read from the stream's options.
        wanted = resolve_language(self._variant, language)
        step = max(1, int(self.CHUNK_SECONDS * rate))
        parts = []
        for start in range(0, samples.size, step):
            stream = self._recognizer.create_stream()
            stream.set_option("language", wanted)
            stream.accept_waveform(rate, samples[start : start + step])
            self._recognizer.decode_stream(stream)
            parts.append((stream.result.text or "").strip())
        text = " ".join(part for part in parts if part)
        return _apply_fixes(text, snapshot, wanted, self._variant)


def _native_log(level: int, message: str) -> None:
    """Route transcribe.cpp's native log into this module's logger.

    1=info, 2=warn, 3=error, 4=debug.  Installed on the library, so it may run
    on a ggml worker thread; logging is thread-safe.
    """
    text = (message or "").strip()
    if not text:
        return
    if level in (2, 3):
        _LOGGER.warning("transcribe.cpp: %s", text)
    else:
        _LOGGER.debug("transcribe.cpp: %s", text)


def _import_transcribe_cpp(variant: str):
    """Import ``transcribe_cpp`` on first use, with the CPU backend only.

    While importing, the library prints one line to stderr that names the CPU
    build it picked; it is left alone, because it helps on an unusual CPU.

    Raises:
        RuntimeError: If the library cannot be imported.
    """
    # Never load the Vulkan backend module (it is large and unused on ARM).
    os.environ.setdefault("TRANSCRIBE_BACKENDS", "cpu")
    try:
        transcribe_cpp = importlib.import_module("transcribe_cpp")
    except Exception as err:  # noqa: BLE001 - any failure means no engine at all
        raise RuntimeError(
            f"variant {variant} needs the transcribe-cpp library, which could "
            f"not be loaded: {err}"
        ) from err
    try:
        transcribe_cpp.set_log_callback(_native_log)
    except Exception:  # noqa: BLE001 - a logging hook is not worth failing on
        _LOGGER.debug("transcribe.cpp log callback could not be installed")
    return transcribe_cpp


#: Q2_K and Q3_K weights need the patched transcribe.cpp library shipped in
#: native/transcribe-cpp; the official 0.6.0 library rejects them on load.
_SMALL_QUANT_VARIANTS = frozenset(
    {"cohere-nano-q3km", "cohere-nano-q3ks", "cohere-nano-q2k"}
)


class GgufTranscriber:
    """Cohere Transcribe 2.0 Nano through transcribe.cpp (GGUF weights).

    One model and one session are loaded at startup and reused; callers
    serialise decodes.  The library accepts only 16 kHz mono float32 PCM and
    splits long audio internally.
    """

    #: Shortest audio the library accepts (20 ms at 16 kHz).
    MIN_SAMPLES = 320

    def __init__(
        self,
        session,
        variant: str,
        words: WordStore | None = None,
        clean_transcript: bool = True,
        *,
        model=None,
        truncated=None,
        readback: ReadBack | None = None,
    ) -> None:
        self._session = session
        # Keep the model alive: the session borrows its memory.
        self._model = model
        self._variant = variant
        self._words = words
        self._clean = clean_transcript
        self._truncated = truncated
        self._readback = readback

    @property
    def variant(self) -> str:
        return self._variant

    @property
    def word_state(self) -> str:
        return word_list_state(self._words)

    def cancel(self) -> None:
        """Abort the running decode; transcribe() raises ``Aborted``."""
        self._session.cancel()

    def prepare(self) -> None:
        """Read model pages that Linux dropped back while the user speaks."""
        if self._readback is not None:
            self._readback.start()

    def transcribe(
        self, samples: np.ndarray, rate: int, language: str | None = None
    ) -> str:
        if rate <= 0:
            raise ValueError(f"sample rate must be positive, got {rate}")
        if samples.size == 0 or samples.size * 50 < rate:
            return ""  # empty or shorter than 20 ms

        snapshot = _snapshot_of(self._words)
        wanted = resolve_language(self._variant, language)
        pcm = np.ascontiguousarray(samples, dtype=np.float32)
        if rate != 16000:
            pcm = resample(pcm, rate, 16000)
        if pcm.size < self.MIN_SAMPLES:
            return ""

        style = "clean" if self._clean else "verbatim"
        try:
            result = self._session.run(
                pcm,
                language=wanted,
                timestamps="none",
                transcript_style=style,
            )
            text = (result.text or "").strip()
            if self._readback is not None:
                self._readback.learn()
        except Exception as err:  # noqa: BLE001 - re-raised unless truncated
            if self._truncated is None or not isinstance(err, self._truncated):
                raise
            _LOGGER.warning(
                "%s: transcript truncated; using the partial transcript",
                self._variant,
            )
            partial = getattr(err, "partial_result", None)
            text = ((getattr(partial, "text", "") or "").strip()) if partial else ""
        return _apply_fixes(text, snapshot, wanted, self._variant)


class StreamingSession:
    """One utterance fed to an online recognizer as the audio arrives."""

    #: Silence appended at the end so the last 560 ms chunk and the encoder's
    #: right context get decoded.
    TAIL_SECONDS = 0.8

    def __init__(
        self,
        recognizer: sherpa_onnx.OnlineRecognizer,
        *,
        snapshot: Snapshot | None = None,
        hotwords: str = "",
    ) -> None:
        self._recognizer = recognizer
        self._snapshot = snapshot
        self._stream = _create_stream(recognizer, hotwords)
        self._rate = 16000

    def accept(self, samples: np.ndarray, rate: int) -> None:
        self._rate = rate
        self._stream.accept_waveform(rate, samples)
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)

    def finish(self) -> str:
        tail = np.zeros(int(self.TAIL_SECONDS * self._rate), dtype=np.float32)
        self._stream.accept_waveform(self._rate, tail)
        self._stream.input_finished()
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        text = (self._recognizer.get_result(self._stream) or "").strip()
        return _apply_fixes(text, self._snapshot, "en")


class StreamingTranscriber:
    """Nemotron streaming: decodes during speech, so little is left at the end."""

    def __init__(
        self,
        recognizer: sherpa_onnx.OnlineRecognizer,
        variant: str,
        words: WordStore | None = None,
    ) -> None:
        self._recognizer = recognizer
        self._variant = variant
        self._words = words

    @property
    def variant(self) -> str:
        return self._variant

    @property
    def word_state(self) -> str:
        return word_list_state(self._words)

    def start_stream(self) -> StreamingSession:
        snapshot = _snapshot_of(self._words)
        hotwords = _stream_hotwords(self._words, snapshot)
        return StreamingSession(self._recognizer, snapshot=snapshot, hotwords=hotwords)

    def transcribe(
        self, samples: np.ndarray, rate: int, language: str | None = None
    ) -> str:
        if samples.size == 0:
            return ""
        session = self.start_stream()
        session.accept(samples, rate)
        return session.finish()


def _gguf_file(directory: Path, spec: Variant) -> Path:
    """The GGUF weights of a file-set variant, preferring the declared name."""
    for item in spec.files:
        if item.name.endswith(".gguf"):
            candidate = directory / item.name
            if candidate.is_file():
                return candidate
    candidates = sorted(directory.glob("*.gguf"))
    if not candidates:
        raise FileNotFoundError(f"no .gguf model in {directory}")
    return candidates[0]


def _load_gguf_recognizer(
    directory: Path,
    variant: str,
    num_threads: int,
    clean_transcript: bool,
    words: WordStore | None,
) -> GgufTranscriber:
    """Load a ``cohere-gguf`` variant through transcribe.cpp."""
    spec = get_variant(variant)
    if words is not None:
        words.set_booster(None)
    model_file = _gguf_file(directory, spec)
    transcribe_cpp = _import_transcribe_cpp(variant)
    try:
        model = transcribe_cpp.Model(str(model_file), backend="cpu")
        session = model.session(n_threads=num_threads)
    except Exception as err:  # noqa: BLE001 - one clear failure for the caller
        hint = ""
        if variant in _SMALL_QUANT_VARIANTS:
            hint = (
                "; it needs the patched transcribe.cpp library from "
                "native/transcribe-cpp"
            )
        raise RuntimeError(
            f"cannot load variant {variant} from {model_file}: {err}{hint}"
        ) from err
    _LOGGER.info(
        "loaded %s transcriber from %s (%d threads)",
        variant,
        model_file,
        num_threads,
    )
    return GgufTranscriber(
        session,
        variant,
        words,
        clean_transcript,
        model=model,
        truncated=transcribe_cpp.errors.OutputTruncated,
        readback=ReadBack(model_file),
    )


def load_recognizer(
    path: Path,
    variant: str,
    num_threads: int = 4,
    clean_transcript: bool = True,
    words: WordStore | None = None,
) -> Transcriber:
    """Build a recognizer for ``variant`` from the extracted directory ``path``.

    ``clean_transcript`` only matters for Cohere: clean leaves out fillers such as
    "uh", verbatim keeps them.  When ``words`` is given, transducers and streaming
    models decode with modified beam search and per-stream hotwords; every model
    gets the word list's spelling fixes.
    """
    spec = get_variant(variant)
    directory = Path(path)
    if spec.kind == "cohere-gguf":
        return _load_gguf_recognizer(
            directory, variant, num_threads, clean_transcript, words
        )
    if spec.kind == "tinyasr":
        if words is not None:
            words.set_booster(None)
        from .tinyasr import TinyAsrTranscriber

        return TinyAsrTranscriber(
            directory, variant, num_threads=num_threads, words=words
        )
    tokens = directory / "tokens.txt"
    if not tokens.is_file():
        raise FileNotFoundError(f"missing tokens file: {tokens}")

    boost_options: dict[str, object] = {}
    if words is not None and spec.kind in ("transducer", "streaming"):
        try:
            vocab = _ensure_bpe_vocab(directory, tokens)
            booster = WordBooster(spec.kind, tokens)
            boost_options = {
                "decoding_method": "modified_beam_search",
                "max_active_paths": 4,
                "modeling_unit": "bpe",
                "bpe_vocab": str(vocab),
            }
        except Exception as err:  # noqa: BLE001 - boosting is optional
            _LOGGER.warning(
                "word list boosting unavailable (%s); decoding greedy without it", err
            )
            booster = WordBooster(spec.kind, tokens, enabled=False)
        words.set_booster(booster)
    elif words is not None:
        words.set_booster(None)

    if spec.kind == "streaming":
        options = dict(boost_options)
        options.setdefault("decoding_method", "greedy_search")
        online = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(_pick(directory, "encoder", int8=spec.is_int8)),
            decoder=str(_pick(directory, "decoder", int8=spec.is_int8)),
            joiner=str(_pick(directory, "joiner", int8=spec.is_int8)),
            tokens=str(tokens),
            num_threads=num_threads,
            model_type="nemo_transducer",
            **options,
        )
        _LOGGER.info(
            "loaded %s streaming recognizer from %s (%d threads)",
            variant,
            directory,
            num_threads,
        )
        return StreamingTranscriber(online, variant, words)

    if spec.kind == "transducer":
        options = dict(boost_options)
        options.setdefault("decoding_method", "greedy_search")
        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(_pick(directory, "encoder", int8=spec.is_int8)),
            decoder=str(_pick(directory, "decoder", int8=spec.is_int8)),
            joiner=str(_pick(directory, "joiner", int8=spec.is_int8)),
            tokens=str(tokens),
            num_threads=num_threads,
            model_type="nemo_transducer",
            **options,
        )
    elif spec.kind == "canary":
        recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_canary(
            encoder=str(_pick(directory, "encoder", int8=spec.is_int8)),
            decoder=str(_pick(directory, "decoder", int8=spec.is_int8)),
            tokens=str(tokens),
            src_lang=spec.languages[0],
            tgt_lang=spec.languages[0],
            num_threads=num_threads,
        )
    elif spec.kind == "cohere":
        recognizer = sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=str(directory / "encoder.onnx"),
            decoder=str(directory / "decoder.onnx"),
            tokens=str(tokens),
            language=spec.languages[0],
            num_threads=num_threads,
            # The model always punctuates; use_itn picks clean or verbatim.
            use_punct=True,
            use_itn=clean_transcript,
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
    if spec.kind == "canary":
        return CanaryTranscriber(recognizer, variant, words)
    if spec.kind == "cohere":
        return CohereTranscriber(recognizer, variant, words)
    return ParakeetTranscriber(recognizer, variant, words)
