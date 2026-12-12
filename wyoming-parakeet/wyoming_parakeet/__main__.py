"""CLI entry point: ``python -m wyoming_parakeet``."""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import sys
from urllib.parse import urlparse

import numpy as np
from wyoming.server import AsyncTcpServer

from . import __version__
from .handler import ParakeetAsrHandler
from .protocols import Transcriber
from .vad import VadPool

_LOGGER = logging.getLogger("wyoming_parakeet")

WARMUP_SECONDS = 1.0
WARMUP_RATE = 16000


def build_parser() -> argparse.ArgumentParser:
    from .models import DEFAULT_VARIANT, VARIANTS
    from .vad import DEFAULT_SILENCE_SECONDS

    parser = argparse.ArgumentParser(
        prog="wyoming_parakeet",
        description=(
            "NVIDIA Parakeet / Canary speech-to-text over the Wyoming protocol."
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
        help="110M English (tdt/ctc), parakeet-v3 (25 langs) or canary (en/de/es/fr)",
    )
    parser.add_argument(
        "--num-threads", type=int, default=4, help="sherpa-onnx CPU threads"
    )
    parser.add_argument(
        "--max-seconds", type=float, default=30.0, help="longest accepted utterance"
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
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="download the model if it is missing",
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
    )
    server = AsyncTcpServer(host=host, port=port)
    _LOGGER.info(
        "listening on %s (variant=%s, vad=%s)",
        uri,
        variant,
        f"on, {vad_pool.silence_seconds:g}s silence" if vad_pool else "off",
    )
    await server.run(handler_factory)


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

    vad_pool: VadPool | None = None
    try:
        path = ensure_model(args.model_dir, args.variant, allow_download=args.download)
        transcriber = load_recognizer(path, args.variant, args.num_threads)
        if args.vad:
            from .vad import ensure_vad_model

            vad_model = ensure_vad_model(args.model_dir, allow_download=args.download)
            vad_pool = VadPool(
                vad_model, args.vad_silence_seconds, max_speech_seconds=args.max_seconds
            )
            vad_pool.release(vad_pool.acquire())  # build one now, not on first use
    except Exception:  # noqa: BLE001 - model problems are fatal; HA restarts the add-on
        _LOGGER.exception("failed to prepare %s recognizer", args.variant)
        return 1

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
            )
        )
    except KeyboardInterrupt:
        _LOGGER.info("interrupted; shutting down")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
