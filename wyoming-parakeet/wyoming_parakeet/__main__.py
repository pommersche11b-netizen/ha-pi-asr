"""CLI entry point: ``python -m wyoming_parakeet``."""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import sys
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from wyoming.server import AsyncTcpServer

from . import __version__
from .handler import ParakeetAsrHandler
from .protocols import Transcriber
from .recordings import Recorder, serve_web
from .vad import VadPool
from .voicelock import (
    DEFAULT_SAMPLES,
    DEFAULT_THRESHOLD,
    PROFILE_FILE,
    VoiceLock,
    ensure_speaker_model,
)

_LOGGER = logging.getLogger("wyoming_parakeet")

WARMUP_SECONDS = 1.0
WARMUP_RATE = 16000


def build_parser() -> argparse.ArgumentParser:
    from .models import DEFAULT_VARIANT, VARIANTS
    from .vad import DEFAULT_SILENCE_SECONDS, SPEECH_THRESHOLD

    parser = argparse.ArgumentParser(
        prog="wyoming_parakeet",
        description=(
            "Parakeet / Canary / Cohere speech-to-text over the Wyoming protocol."
        ),
    )
    parser.add_argument("--uri", default="tcp://0.0.0.0:10300", help="listen URI")
    parser.add_argument(
        "--model-dir", type=str, required=True, help="where archives are extracted"
    )
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS),
        default=DEFAULT_VARIANT,
        help=(
            "110M English (tdt/ctc), parakeet-v3 (25 langs), canary (en/de/es/fr) "
            "or cohere-nano (14 langs)"
        ),
    )
    parser.add_argument(
        "--num-threads", type=int, default=4, help="sherpa-onnx CPU threads"
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=30.0,
        help=(
            "longest accepted utterance in audio seconds; what arrived is "
            "transcribed when the cap is reached"
        ),
    )
    parser.add_argument(
        "--vad",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="detect end of speech here (Silero VAD) instead of in the client",
    )
    parser.add_argument(
        "--vad-silence-seconds",
        type=float,
        default=DEFAULT_SILENCE_SECONDS,
        help="seconds of silence that end a voice command (with --vad)",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=SPEECH_THRESHOLD,
        help="how sure Silero must be that a window is speech, 0.05-0.95 (with --vad)",
    )
    parser.add_argument(
        "--clean-transcript",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "cohere-nano-int8 only: leave out fillers such as 'uh' "
            "(--no-clean-transcript keeps them)"
        ),
    )
    parser.add_argument(
        "--slow-client",
        action="store_true",
        help=(
            "compatibility for devices that upload far below real time (needs "
            "--vad): transcribe a detected slow stream at the configured audio "
            "duration or delivery gap"
        ),
    )
    parser.add_argument(
        "--slow-client-seconds",
        type=float,
        default=3.0,
        help=(
            "detected slow stream audio limit and delivery gap in seconds "
            "(with --slow-client and --vad)"
        ),
    )
    parser.add_argument(
        "--voice-lock",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="only transcribe the enrolled voice (speaker verification)",
    )
    parser.add_argument(
        "--voice-lock-samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help="commands used to enrol the voice after the lock is switched on or reset",
    )
    parser.add_argument(
        "--voice-lock-threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="minimum similarity (0-1) to the enrolled voice",
    )
    parser.add_argument(
        "--voice-lock-reset",
        action="store_true",
        help="delete the enrolled voice at startup and enrol again",
    )
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="download the model if it is missing",
    )
    parser.add_argument(
        "--debug-recordings",
        type=int,
        default=0,
        help="keep the last N commands as WAV files for troubleshooting (0 = off)",
    )
    parser.add_argument(
        "--debug-dir",
        default="/share/parakeet-debug",
        help="where --debug-recordings writes its WAV files",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=0,
        help="serve the recordings page on this port (0 = off)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="logging verbosity",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    return parser


def _split_uri(uri: str) -> tuple[str, int]:
    parsed = urlparse(uri)
    if parsed.scheme != "tcp" or not parsed.hostname:
        raise ValueError(f"expected tcp://host:port, got {uri!r}")
    return parsed.hostname, parsed.port or 10300


def warm_up(transcriber: Transcriber) -> None:
    """Decode a second of silence so the first request skips ONNX init."""
    silence = np.zeros(int(WARMUP_SECONDS * WARMUP_RATE), dtype=np.float32)
    transcriber.transcribe(silence, WARMUP_RATE)
    _LOGGER.debug("warm-up decode finished")


async def serve(
    uri: str,
    transcriber: Transcriber,
    *,
    max_seconds: float,
    variant: str,
    version: str = __version__,
    lock: asyncio.Lock | None = None,
    vad_pool: VadPool | None = None,
    voice_lock: VoiceLock | None = None,
    recorder: Recorder | None = None,
    slow_client: bool = False,
    slow_client_seconds: float = 3.0,
) -> None:
    host, port = _split_uri(uri)
    lock = lock if lock is not None else asyncio.Lock()
    handler_factory = functools.partial(
        ParakeetAsrHandler,
        transcriber=transcriber,
        max_seconds=max_seconds,
        variant=variant,
        version=version,
        lock=lock,
        vad_pool=vad_pool,
        voice_lock=voice_lock,
        recorder=recorder,
        slow_client=slow_client,
        slow_client_seconds=slow_client_seconds,
    )
    server = AsyncTcpServer(host=host, port=port)
    _LOGGER.info(
        "listening on %s (variant=%s, vad=%s, voice lock=%s)",
        uri,
        variant,
        _vad_state(vad_pool),
        _lock_state(voice_lock),
    )
    await server.run(handler_factory)


def _vad_state(pool: VadPool | None) -> str:
    if pool is None:
        return "off"
    return f"on, {pool.silence_seconds:g}s silence, threshold {pool.threshold:g}"


def _lock_state(lock: VoiceLock | None) -> str:
    if lock is None:
        return "off"
    if lock.enrolled:
        return f"on, enrolled, threshold {lock.threshold:g}"
    return f"on, enrolling {lock.enrolled_count}/{lock.samples}"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    from .download import ensure_model
    from .models import load_recognizer

    if args.vad and not 0.05 <= args.vad_silence_seconds <= 10:
        _LOGGER.error("--vad-silence-seconds must be between 0.05 and 10")
        return 2

    if args.vad and not 0.05 <= args.vad_threshold <= 0.95:
        _LOGGER.error("--vad-threshold must be between 0.05 and 0.95")
        return 2

    if not 0 <= args.debug_recordings <= 500:
        _LOGGER.error("--debug-recordings must be between 0 and 500")
        return 2

    if not 1 <= args.slow_client_seconds <= 120:
        _LOGGER.error("--slow-client-seconds must be between 1 and 120")
        return 2

    if args.slow_client and not args.vad:
        _LOGGER.warning(
            "--slow-client has no effect without --vad; enable voice activity "
            "detection to use it"
        )

    if not 0 <= args.web_port <= 65535:
        _LOGGER.error("--web-port must be between 0 and 65535")
        return 2

    if args.voice_lock and not (
        1 <= args.voice_lock_samples <= 20 and 0.0 < args.voice_lock_threshold < 1.0
    ):
        _LOGGER.error("--voice-lock-samples must be 1-20 and threshold between 0 and 1")
        return 2

    vad_pool: VadPool | None = None
    voice_lock: VoiceLock | None = None
    recorder: Recorder | None = None
    try:
        path = ensure_model(args.model_dir, args.variant, allow_download=args.download)
        transcriber = load_recognizer(
            path, args.variant, args.num_threads, args.clean_transcript
        )
        if args.vad:
            from .vad import ensure_vad_model

            vad_model = ensure_vad_model(args.model_dir, allow_download=args.download)
            vad_pool = VadPool(
                vad_model,
                args.vad_silence_seconds,
                max_speech_seconds=args.max_seconds,
                threshold=args.vad_threshold,
            )
            vad_pool.release(vad_pool.acquire())  # build one now, not on first use
        if args.voice_lock:
            speaker_model = ensure_speaker_model(
                args.model_dir, allow_download=args.download
            )
            voice_lock = VoiceLock(
                Path(args.model_dir) / PROFILE_FILE,
                samples=args.voice_lock_samples,
                threshold=args.voice_lock_threshold,
                model=speaker_model,
                num_threads=args.num_threads,
            )
            if args.voice_lock_reset:
                voice_lock.reset()
    except Exception:  # noqa: BLE001 - model problems are fatal; HA restarts the add-on
        _LOGGER.exception("failed to prepare %s recognizer", args.variant)
        return 1

    if args.debug_recordings > 0 or args.web_port > 0:
        try:
            recorder = Recorder(Path(args.debug_dir), args.debug_recordings)
        except OSError:
            _LOGGER.exception(
                "cannot use debug directory %s; continuing without recordings",
                args.debug_dir,
            )
    if recorder is not None:
        _LOGGER.info(
            "recordings: %s",
            f"keeping the last {recorder.keep} in {recorder.directory}"
            if recorder.keep > 0
            else f"off, {recorder.directory} is empty",
        )
    if args.web_port > 0:
        if recorder is not None:
            try:
                serve_web(recorder, args.web_port)
            except OSError:
                _LOGGER.exception(
                    "cannot serve the recordings page on port %d; continuing",
                    args.web_port,
                )
        else:
            _LOGGER.error("recordings page needs a debug directory; not starting it")

    try:
        warm_up(transcriber)
    except Exception:  # noqa: BLE001 - a failed warm-up is not fatal
        _LOGGER.exception("warm-up decode failed; continuing")

    try:
        asyncio.run(
            serve(
                args.uri,
                transcriber,
                max_seconds=args.max_seconds,
                variant=args.variant,
                vad_pool=vad_pool,
                voice_lock=voice_lock,
                recorder=recorder,
                slow_client=args.slow_client,
                slow_client_seconds=args.slow_client_seconds,
            )
        )
    except KeyboardInterrupt:
        _LOGGER.info("interrupted; shutting down")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
