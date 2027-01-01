"""CLI entry point: ``python -m wyoming_parakeet``."""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import math
import signal
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from wyoming.server import AsyncTcpServer

from . import __version__
from .discovery import announce
from .early import (
    FLOAT_TOLERANCE,
    PAUSE_MARGIN_SECONDS,
    SECTION_MIN_SECONDS,
    SECTION_OVERLAP_SECONDS,
    SECTION_PAUSE_SECONDS,
    SECTION_SOFT_SECONDS,
    EarlyDecoder,
    SectionSettings,
    silence_too_short,
)
from .handler import ParakeetAsrHandler
from .pauses import MAX_PAUSE_SECONDS, PauseCutter
from .protocols import Transcriber
from .recordings import Recorder, serve_web
from .status import HEARTBEAT_SECONDS, DecodeSpeed, Status
from .vad import VadPool
from .voicelock import (
    DEFAULT_SAMPLES,
    DEFAULT_THRESHOLD,
    PROFILE_FILE,
    VoiceLock,
    ensure_speaker_model,
)
from .words import WordStore

_LOGGER = logging.getLogger("wyoming_parakeet")

WARMUP_SECONDS = 1.0
WARMUP_RATE = 16000


def build_parser() -> argparse.ArgumentParser:
    from .models import DEFAULT_VARIANT, VARIANTS
    from .vad import DEFAULT_SILENCE_SECONDS, EARLY_SILENCE_SECONDS, SPEECH_THRESHOLD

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
            "110M English (tdt/ctc), parakeet-v3 (25 langs), canary (en/de/es/fr), "
            "cohere-nano (14 langs; int8 or smaller GGUF q4km/q4ks/q3km/q3ks/q2k), "
            "cohere-2b-q4km (14 langs, 2B) or tinyasr (8 langs)"
        ),
    )
    parser.add_argument(
        "--num-threads", type=int, default=4, help="CPU threads for the model"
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
        "--early-decode",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "start decoding at the first short pause and keep the result if the "
            "command ends there (needs --vad and a transcribe.cpp model)"
        ),
    )
    parser.add_argument(
        "--section-decode",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "with --early-decode: keep pauses of section-pause-seconds or more "
            "with section-min-seconds of speech as finished sections and decode "
            "only the rest later"
        ),
    )
    parser.add_argument(
        "--early-pause-seconds",
        type=_float_range(0.2, 3.0),
        default=EARLY_SILENCE_SECONDS,
        help="seconds of silence that start an early decode (with --early-decode)",
    )
    parser.add_argument(
        "--early-threshold",
        type=_float_range(0.1, 0.95),
        default=None,
        help=(
            "Silero threshold for the early pause detector, 0.1-0.95 "
            "(default: follow --vad-threshold)"
        ),
    )
    parser.add_argument(
        "--section-min-seconds",
        type=_float_range(1.0, 60.0),
        default=SECTION_MIN_SECONDS,
        help="shortest speech before a pause keeps a section (with --section-decode)",
    )
    parser.add_argument(
        "--section-pause-seconds",
        type=_float_range(0.2, 5.0),
        default=SECTION_PAUSE_SECONDS,
        help="shortest pause that keeps a section (with --section-decode)",
    )
    parser.add_argument(
        "--section-soft-seconds",
        type=_float_range(1.0, 300.0),
        default=SECTION_SOFT_SECONDS,
        help=(
            "section length from which any early pause keeps a section "
            "(with --section-decode)"
        ),
    )
    parser.add_argument(
        "--section-overlap-seconds",
        type=_float_range(0.0, 3.0),
        default=SECTION_OVERLAP_SECONDS,
        help=(
            "seconds of the previous section's speech each section repeats "
            "(with --section-decode)"
        ),
    )
    parser.add_argument(
        "--resume-listening",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "when the detected end is decoded, keep listening and continue "
            "the command if speech resumes before the transcript is sent "
            "(needs --vad)"
        ),
    )
    parser.add_argument(
        "--clean-transcript",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Cohere models only: leave out fillers such as 'uh' "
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
        "--word-lists",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "boost listed words while decoding (tdt/streaming models) and fix "
            "their spelling in the transcript (every model)"
        ),
    )
    parser.add_argument(
        "--words-file",
        default="",
        help=(
            "JSON file for word list settings (empty: use defaults in memory; "
            "the web page cannot save)"
        ),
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


def _float_range(low: float, high: float):
    """Argparse type: a finite float inside ``[low, high]``."""

    def parse(raw: str) -> float:
        try:
            value = float(raw)
        except ValueError as err:
            raise argparse.ArgumentTypeError(f"not a number: {raw!r}") from err
        if not math.isfinite(value) or not low <= value <= high:
            raise argparse.ArgumentTypeError(
                f"must be between {low:g} and {high:g}, got {raw!r}"
            )
        return value

    return parse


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


def _exit_on_sigterm() -> None:
    """Stop at once when Home Assistant stops the add-on during a download.

    We run as PID 1, for which the kernel ignores SIGTERM without a handler; the
    Wyoming server installs its own once it runs.
    """

    def stop(_signum, _frame) -> None:
        raise SystemExit(0)

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, stop)


async def _heartbeat(status: Status) -> None:
    while True:
        status.beat()
        await asyncio.sleep(HEARTBEAT_SECONDS)


async def serve(
    uri: str,
    transcriber: Transcriber,
    *,
    max_seconds: float,
    variant: str,
    version: str = __version__,
    lock: asyncio.Lock | None = None,
    vad_pool: VadPool | None = None,
    pause_cutter: PauseCutter | None = None,
    voice_lock: VoiceLock | None = None,
    recorder: Recorder | None = None,
    slow_client: bool = False,
    slow_client_seconds: float = 3.0,
    status: Status | None = None,
    early_decode: bool = False,
    section_decode: bool = False,
    section_settings: SectionSettings | None = None,
    resume_listening: bool = False,
) -> None:
    host, port = _split_uri(uri)
    if status is None:
        status = Status(version=version, variant=variant, vad=_vad_state(vad_pool))
        status.set_phase("ready")
    lock = lock if lock is not None else asyncio.Lock()
    needs_early = early_decode or resume_listening
    early_decoder = EarlyDecoder(transcriber, lock) if needs_early else None
    handler_factory = functools.partial(
        ParakeetAsrHandler,
        transcriber=transcriber,
        max_seconds=max_seconds,
        variant=variant,
        version=version,
        lock=lock,
        vad_pool=vad_pool,
        pause_cutter=pause_cutter,
        voice_lock=voice_lock,
        recorder=recorder,
        slow_client=slow_client,
        slow_client_seconds=slow_client_seconds,
        speed=DecodeSpeed(),
        early_decoder=early_decoder,
        section_decode=section_decode,
        section_settings=section_settings,
        resume_listening=resume_listening,
        early_decode=early_decode,
    )
    server = AsyncTcpServer(host=host, port=port)
    _LOGGER.info(
        "listening on %s (variant=%s, vad=%s, voice lock=%s)",
        uri,
        variant,
        _vad_state(vad_pool),
        _lock_state(voice_lock),
    )
    beat = asyncio.create_task(_heartbeat(status))
    discovery = asyncio.create_task(announce(host, port))
    try:
        await server.run(handler_factory)
    finally:
        beat.cancel()
        discovery.cancel()
        await asyncio.gather(beat, discovery, return_exceptions=True)


def _vad_state(pool: VadPool | None) -> str:
    if pool is None:
        return "off"
    return f"on, {pool.silence_seconds:g}s silence, threshold {pool.threshold:g}"


def _vad_args_state(args: argparse.Namespace) -> str:
    if not args.vad:
        return "off"
    return (
        f"on, {args.vad_silence_seconds:g}s silence, threshold {args.vad_threshold:g}"
    )


def _lock_state(lock: VoiceLock | None) -> str:
    if lock is None:
        return "off"
    if lock.enrolled:
        return f"on, enrolled, threshold {lock.threshold:g}"
    return f"on, enrolling {lock.enrolled_count}/{lock.samples}"


def _warn_low_memory(variant: str) -> None:
    """Warn once when the 2B model starts on a machine with under 4 GB RAM."""
    if variant != "cohere-2b-q4km":
        return
    try:
        with open("/proc/meminfo", encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                    break
            else:
                return
    except Exception:  # noqa: BLE001 - /proc/meminfo is not always readable
        return
    if total < 4 << 30:
        _LOGGER.warning(
            "%s needs about 1.5 GB of memory; this machine has only %.1f GB of RAM",
            variant,
            total / (1 << 30),
        )


def _pause_cuts_enabled(variant: str, vad: bool, silence_seconds: float) -> bool:
    """Whether silence cutting can help this variant and VAD configuration."""
    from .models import get_variant

    if get_variant(variant).kind not in ("cohere", "cohere-gguf"):
        return False
    return not vad or silence_seconds > MAX_PAUSE_SECONDS


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    _warn_low_memory(args.variant)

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

    if not 1 <= args.num_threads <= 16:
        _LOGGER.error("--num-threads must be between 1 and 16")
        return 2

    if not 5 <= args.max_seconds <= 300:
        _LOGGER.error("--max-seconds must be between 5 and 300")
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
    pause_cutter: PauseCutter | None = None
    voice_lock: VoiceLock | None = None
    recorder: Recorder | None = None
    words_store = WordStore(args.words_file or None)
    status = Status(
        version=__version__, variant=args.variant, vad=_vad_args_state(args)
    )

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
        # Started before the model download so "Open Web UI" shows the status
        # page instead of a 502 while the model is fetched.
        try:
            serve_web(
                recorder,
                args.web_port,
                status,
                words=words_store,
                word_lists=args.word_lists,
            )
        except OSError:
            _LOGGER.exception(
                "cannot serve the recordings page on port %d; continuing",
                args.web_port,
            )

    _exit_on_sigterm()
    status.set_phase(f"preparing model {args.variant}")
    try:
        path = ensure_model(args.model_dir, args.variant, allow_download=args.download)
        transcriber = load_recognizer(
            path,
            args.variant,
            args.num_threads,
            args.clean_transcript,
            words=words_store if args.word_lists else None,
        )
        cuts_pauses = _pause_cuts_enabled(
            args.variant, args.vad, args.vad_silence_seconds
        )
        vad_model: Path | None = None
        if args.vad or cuts_pauses:
            from .vad import ensure_vad_model

            try:
                vad_model = ensure_vad_model(
                    args.model_dir, allow_download=args.download
                )
            except Exception:
                if args.vad:
                    raise
                _LOGGER.warning(
                    "silence cutting needs the VAD model; continuing without it",
                    exc_info=True,
                )
        if args.vad:
            assert vad_model is not None
            vad_pool = VadPool(
                vad_model,
                args.vad_silence_seconds,
                max_speech_seconds=args.max_seconds,
                threshold=args.vad_threshold,
                early_pause_seconds=args.early_pause_seconds,
                early_threshold=args.early_threshold,
            )
            vad_pool.release(vad_pool.acquire())  # build one now, not on first use
        if cuts_pauses and vad_model is not None:
            try:
                pause_cutter = PauseCutter(vad_model, args.max_seconds)
            except Exception:
                _LOGGER.warning(
                    "silence cutting could not start; continuing without it",
                    exc_info=True,
                )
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
        status.set_phase("failed")
        _LOGGER.exception("failed to prepare %s recognizer", args.variant)
        return 1

    early_decode = args.early_decode
    early_reasons: list[str] = []
    if early_decode:
        if not args.vad:
            early_reasons.append("--vad is off (enable voice activity detection)")
        if not callable(getattr(transcriber, "cancel", None)):
            early_reasons.append(
                f"{args.variant} cannot cancel a running decode "
                "(use cohere-nano-q4km, -q4ks, -q3km, -q3ks, -q2k or cohere-2b-q4km)"
            )
        if silence_too_short(args.vad_silence_seconds, args.early_pause_seconds):
            early_reasons.append(
                f"--vad-silence-seconds is {args.vad_silence_seconds:g} "
                "(raise it above "
                f"{args.early_pause_seconds + PAUSE_MARGIN_SECONDS:g})"
            )
        if early_reasons:
            _LOGGER.warning(
                "--early-decode has no effect: %s; leaving early decode off",
                "; ".join(early_reasons),
            )
            early_decode = False
        else:
            saved = args.vad_silence_seconds - args.early_pause_seconds
            if args.early_threshold is not None:
                threshold = args.early_threshold
                threshold_source = "early_threshold"
            else:
                threshold = args.vad_threshold
                threshold_source = "vad_threshold"
            _LOGGER.info(
                "early decode: on (starts after %g s of silence, up to %g s sooner); "
                "threshold %g (%s)",
                args.early_pause_seconds,
                saved,
                threshold,
                threshold_source,
            )

    section_settings = SectionSettings(
        min_seconds=args.section_min_seconds,
        pause_seconds=args.section_pause_seconds,
        soft_seconds=args.section_soft_seconds,
        overlap_seconds=args.section_overlap_seconds,
    )
    section_pause = section_settings.effective_pause_seconds(args.early_pause_seconds)
    section_decode = args.section_decode
    if section_decode:
        reasons = []
        if not early_decode:
            if args.early_decode:
                reasons.append(
                    "early decode has no effect (" + "; ".join(early_reasons) + ")"
                )
            else:
                reasons.append("early decode is off")
        if silence_too_short(args.vad_silence_seconds, section_pause):
            reasons.append(
                f"--vad-silence-seconds is {args.vad_silence_seconds:g} "
                f"(raise it above {section_pause + PAUSE_MARGIN_SECONDS:g})"
            )
        if reasons:
            _LOGGER.warning(
                "--section-decode has no effect: %s; leaving section decode off",
                "; ".join(reasons),
            )
            section_decode = False
        else:
            overlap_note = (
                ", each repeats the last %g s of the one before"
                % section_settings.overlap_seconds
                if section_settings.overlap_seconds > 0
                else ""
            )
            if args.section_pause_seconds < args.early_pause_seconds - FLOAT_TOLERANCE:
                _LOGGER.info(
                    "section decode: section pause of %g s is shorter than the "
                    "early pause of %g s; the early pause is what counts",
                    args.section_pause_seconds,
                    args.early_pause_seconds,
                )
            if (
                section_settings.soft_seconds
                <= section_settings.min_seconds + FLOAT_TOLERANCE
            ):
                _LOGGER.info(
                    "section decode: on (keeps sections of at least %g s at any "
                    "early pause from %g s on%s)",
                    section_settings.min_seconds,
                    section_pause,
                    overlap_note,
                )
            else:
                _LOGGER.info(
                    "section decode: on (keeps sections of at least %g s at pauses "
                    "of at least %g s; from %g s on at any short pause%s)",
                    section_settings.min_seconds,
                    section_pause,
                    section_settings.soft_seconds,
                    overlap_note,
                )

    resume_listening = args.resume_listening
    if resume_listening:
        resume_reasons = []
        if not args.vad:
            resume_reasons.append("--vad is off (enable voice activity detection)")
        from .models import get_variant

        if get_variant(args.variant).kind == "streaming":
            resume_reasons.append(
                f"{args.variant} is a streaming model that decodes while you speak"
            )
        if resume_reasons:
            _LOGGER.warning(
                "--resume-listening has no effect: %s; leaving resume listening off",
                "; ".join(resume_reasons),
            )
            resume_listening = False
        else:
            _LOGGER.info(
                "resume listening: on (the command goes on if you speak again "
                "before the text is sent)"
            )

    try:
        warm_up(transcriber)
    except Exception:  # noqa: BLE001 - a failed warm-up is not fatal
        _LOGGER.exception("warm-up decode failed; continuing")

    if args.word_lists:
        snapshot = words_store.snapshot
        booster = words_store.booster
        if booster is not None:
            not_boosted = len(booster.plan(snapshot).unboosted)
        else:
            not_boosted = len(snapshot.entries)
        _LOGGER.info(
            "word lists: on, %d words, strength %s, %d not boosted by this model",
            len(snapshot.entries),
            snapshot.strength,
            not_boosted,
        )
    else:
        _LOGGER.info("word lists: off")

    if pause_cutter is not None:
        _LOGGER.info(
            "silence cutting: on (pauses over %.1f s shortened for %s)",
            MAX_PAUSE_SECONDS,
            args.variant,
        )

    status.set_phase("ready")

    try:
        asyncio.run(
            serve(
                args.uri,
                transcriber,
                max_seconds=args.max_seconds,
                variant=args.variant,
                vad_pool=vad_pool,
                pause_cutter=pause_cutter,
                voice_lock=voice_lock,
                recorder=recorder,
                slow_client=args.slow_client,
                slow_client_seconds=args.slow_client_seconds,
                status=status,
                early_decode=early_decode,
                section_decode=section_decode,
                section_settings=section_settings,
                resume_listening=resume_listening,
            )
        )
    except KeyboardInterrupt:
        _LOGGER.info("interrupted; shutting down")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
