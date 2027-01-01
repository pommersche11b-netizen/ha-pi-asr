"""TinyASR through its C API (tinyasr_file_*: whole-file full-context pass).

The Rust library is loaded lazily, only when the ``tinyasr`` variant starts, so
a missing or broken ``libtinyasr.so`` cannot affect any other variant.  The
declarations below follow upstream ``include/tinyasr.h`` and ``src/ffi.rs``:
strings returned by the library are owned by the object they came from and stay
valid only until its next call, so each one is copied immediately.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import platform
import threading
from pathlib import Path

import numpy as np

from .audio import resample
from .models import _apply_fixes, _snapshot_of, resolve_language, word_list_state

_LOGGER = logging.getLogger(__name__)

#: Error text buffer size passed to the C API (the header's own example uses
#: 512).
_ERR_BYTES = 512
#: Shortest audio the library accepts (20 ms at 16 kHz).
MIN_SAMPLES = 320

#: Language code -> language pack file stem.
PACKS = {
    "en": "en-ru-uk",
    "ru": "en-ru-uk",
    "uk": "en-ru-uk",
    "fr": "fr-de",
    "de": "fr-de",
    "es": "en-es-it-pt",
    "it": "en-es-it-pt",
    "pt": "en-es-it-pt",
}
DEFAULT_PACK = "en-ru-uk"
VAD_FILE = "silero_vad.onnx"


class TinyAsrError(RuntimeError):
    """The tinyasr C library or one of its calls failed."""


def _err_text(err: ctypes.Array[ctypes.c_char]) -> str:
    return err.value.decode("utf-8", "replace") if err.value else ""


class CtypesLibrary:
    """Thin ctypes binding for the functions used by the wrapper."""

    def __init__(self, path: os.PathLike[str] | str) -> None:
        self.path = str(path)
        try:
            lib = ctypes.CDLL(self.path)
        except OSError as err:
            raise TinyAsrError(f"cannot load {self.path}: {err}") from err
        try:
            self._lib = lib
            self._bind()
        except Exception as err:  # noqa: BLE001 - a broken library is one clear error
            raise TinyAsrError(f"cannot use {self.path}: {err}") from err

    def _bind(self) -> None:
        lib = self._lib
        lib.tinyasr_load_file.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_free.restype = None
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_set_threads.restype = None
        lib.tinyasr_file_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.tinyasr_file_new.restype = ctypes.c_void_p
        lib.tinyasr_file_push.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.tinyasr_file_push.restype = None
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_finish.restype = None
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_void_p
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_free.restype = None

    def load_file(self, asr_path: Path, vad_path: Path):
        err = ctypes.create_string_buffer(_ERR_BYTES)
        handle = self._lib.tinyasr_load_file(
            os.fsencode(asr_path),
            os.fsencode(vad_path),
            ctypes.cast(err, ctypes.c_void_p),
            len(err),
        )
        if not handle:
            raise TinyAsrError(
                f"cannot load {asr_path} and {vad_path}: "
                f"{_err_text(err) or 'unknown error'}"
            )
        return handle

    def free_models(self, models) -> None:
        self._lib.tinyasr_free(models)

    def set_threads(self, models, threads: int) -> None:
        self._lib.tinyasr_set_threads(models, int(threads))

    def file_new(self, models, language: str, beam: int = 0):
        err = ctypes.create_string_buffer(_ERR_BYTES)
        handle = self._lib.tinyasr_file_new(
            models,
            language.encode("ascii"),
            int(beam),
            ctypes.cast(err, ctypes.c_void_p),
            len(err),
        )
        if not handle:
            raise TinyAsrError(
                f"cannot start recognition in {language}: "
                f"{_err_text(err) or 'unknown error'}"
            )
        return handle

    def file_push(self, file, samples: np.ndarray) -> None:
        pcm = np.ascontiguousarray(samples, dtype=np.float32)
        ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._lib.tinyasr_file_push(file, ptr, pcm.size)

    def file_finish(self, file) -> None:
        self._lib.tinyasr_file_finish(file)

    def file_next(self, file) -> str | None:
        ptr = self._lib.tinyasr_file_next(file)
        if not ptr:
            return None
        # Copy now: the library reuses its buffer on the next call.
        return ctypes.string_at(ptr).decode("utf-8", "replace")

    def file_free(self, file) -> None:
        self._lib.tinyasr_file_free(file)


def _arch_name() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "x86_64"
    if machine in ("aarch64", "arm64"):
        return "aarch64"
    raise TinyAsrError(f"tinyasr has no library for this CPU architecture: {machine}")


def _library_paths() -> list[Path]:
    """Where the native library may live, most specific first."""
    override = os.environ.get("WYOMING_PARAKEET_TINYASR_LIB")
    if override:
        return [Path(override)]
    here = Path(__file__).resolve()
    return [
        here.parent / "libtinyasr.so",
        here.parents[1] / "native" / "tinyasr" / _arch_name() / "libtinyasr.so",
        Path("/usr/local/lib/libtinyasr.so"),
        Path("/usr/lib/libtinyasr.so"),
    ]


def load_library(variant: str = "tinyasr") -> CtypesLibrary:
    """Load libtinyasr.so, or raise an error naming the variant."""
    paths = _library_paths()
    errors = []
    for path in paths:
        if not path.is_file():
            errors.append(f"{path}: not found")
            continue
        try:
            return CtypesLibrary(path)
        except TinyAsrError as err:
            errors.append(str(err))
    detail = "; ".join(errors)
    raise TinyAsrError(
        f"variant {variant} needs the tinyasr library, which could not be "
        f"loaded ({detail})"
    )


def _join_words(words: list[dict]) -> str:
    """Join word objects; a word with ``"join": true`` gets no space before it."""
    text = ""
    for word in words:
        token = str(word.get("text", ""))
        if not token:
            continue
        if text and not word.get("join"):
            text += " "
        text += token
    return text


class TinyAsrTranscriber:
    """TinyASR full-context transcription with lazy per-language packs."""

    def __init__(
        self,
        directory: Path,
        variant: str = "tinyasr",
        num_threads: int = 4,
        words=None,
        *,
        library=None,
    ) -> None:
        self._directory = Path(directory)
        self._variant = variant
        self._words = words
        self._threads = int(num_threads)
        self._lib = library if library is not None else load_library(variant)
        self._models: dict[str, object] = {}
        self._lock = threading.Lock()
        self._closed = False
        # English shares en-ru-uk, which is always loaded at startup.
        self._load_pack(DEFAULT_PACK)

    @property
    def variant(self) -> str:
        return self._variant

    @property
    def word_state(self) -> str:
        return word_list_state(self._words)

    @property
    def loaded_packs(self) -> tuple[str, ...]:
        return tuple(self._models)

    def _pack_for(self, language: str) -> str:
        return PACKS[language]

    def _load_pack(self, pack: str):
        with self._lock:
            models = self._models.get(pack)
            if models is not None:
                return models
            asr_path = self._directory / f"{pack}.tzf"
            vad_path = self._directory / VAD_FILE
            _LOGGER.info(
                "tinyasr: loading language pack %s from %s (~50 MB)",
                pack,
                self._directory,
            )
            models = self._lib.load_file(asr_path, vad_path)
            try:
                self._lib.set_threads(models, self._threads)
            except Exception:
                self._lib.free_models(models)
                raise
            self._models[pack] = models
            return models

    def _models_for(self, language: str):
        """Models for a resolved language; a failed lazy load returns None."""
        pack = self._pack_for(language)
        if pack in self._models:
            return self._models[pack]
        try:
            return self._load_pack(pack)
        except Exception:  # noqa: BLE001 - a failed lazy load must not kill the service
            _LOGGER.exception(
                "tinyasr: could not load language pack %s for %s; returning an "
                "empty transcript",
                pack,
                language,
            )
            return None

    def transcribe(
        self, samples: np.ndarray, rate: int, language: str | None = None
    ) -> str:
        if rate <= 0:
            raise ValueError(f"sample rate must be positive, got {rate}")
        if samples.size == 0 or samples.size * 50 < rate:
            return ""  # empty or shorter than 20 ms
        if self._closed:
            raise RuntimeError("tinyasr transcriber is closed")

        snapshot = _snapshot_of(self._words)
        wanted = resolve_language(self._variant, language)
        pcm = np.ascontiguousarray(samples, dtype=np.float32)
        if rate != 16000:
            pcm = resample(pcm, rate, 16000)
        if pcm.size < MIN_SAMPLES:
            return ""
        # A Rust panic aborts the whole process (panic = "abort"), so never
        # hand the library NaN or values outside [-1, 1].
        pcm = np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0)
        pcm = np.ascontiguousarray(np.clip(pcm, -1.0, 1.0), dtype=np.float32)

        models = self._models_for(wanted)
        if models is None:
            return ""

        file = None
        try:
            file = self._lib.file_new(models, wanted, 0)
            self._lib.file_push(file, pcm)
            self._lib.file_finish(file)
            words: list[dict] = []
            while True:
                raw = self._lib.file_next(file)
                if raw is None:
                    break
                piece = json.loads(raw)
                if isinstance(piece, list):
                    words.extend(piece)
                elif isinstance(piece, dict):
                    words.append(piece)
            text = _join_words(words).strip()
        finally:
            if file is not None:
                self._lib.file_free(file)
        return _apply_fixes(text, snapshot, wanted, self._variant)

    def close(self) -> None:
        """Free every loaded language pack."""
        if self._closed:
            return
        self._closed = True
        with self._lock:
            models = list(self._models.values())
            self._models.clear()
            for handle in models:
                try:
                    self._lib.free_models(handle)
                except Exception:  # noqa: BLE001 - keep freeing the rest
                    _LOGGER.debug("tinyasr: freeing a model failed", exc_info=True)
