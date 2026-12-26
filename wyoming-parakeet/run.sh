#!/usr/bin/env bash
# Container entry point for the Wyoming Parakeet ASR add-on.
#
# Reads /data/options.json (written by the HA supervisor), then execs the
# server so it becomes PID 1 and receives supervisor signals directly.  The
# Wyoming discovery record is posted by the server once its listener runs.
set -euo pipefail

OPTIONS_FILE=/data/options.json
PORT=10300

opt() {  # opt <key> <default>
    if [ -f "${OPTIONS_FILE}" ]; then
        jq -r --arg k "$1" --arg d "$2" 'if .[$k] == null then $d else (.[$k] | tostring) end' \
            "${OPTIONS_FILE}" 2>/dev/null || printf '%s' "$2"
    else
        printf '%s' "$2"
    fi
}

VARIANT=$(opt variant "tdt-int8")
NUM_THREADS=$(opt num_threads "4")
MAX_SECONDS=$(opt max_seconds "30")
LOG_LEVEL=$(opt log_level "INFO")
VAD=$(opt vad "true")
VAD_SILENCE_SECONDS=$(opt vad_silence_seconds "0.7")
VAD_THRESHOLD=$(opt vad_threshold "0.5")
EARLY_DECODE=$(opt early_decode "false")
SECTION_DECODE=$(opt section_decode "false")
EARLY_PAUSE_SECONDS=$(opt early_pause_seconds "0.3")
EARLY_THRESHOLD=$(opt early_threshold "")
SECTION_MIN_SECONDS=$(opt section_min_seconds "4")
SECTION_PAUSE_SECONDS=$(opt section_pause_seconds "0.5")
SECTION_SOFT_SECONDS=$(opt section_soft_seconds "8")
SECTION_OVERLAP_SECONDS=$(opt section_overlap_seconds "0")
RESUME_LISTENING=$(opt resume_listening "false")
DEBUG_RECORDINGS=$(opt debug_recordings "0")
CLEAN_TRANSCRIPT=$(opt clean_transcript "true")
CLEAN_ARGS=(--clean-transcript)
if [ "${CLEAN_TRANSCRIPT}" != "true" ]; then
    CLEAN_ARGS=(--no-clean-transcript)
fi
WORD_LISTS=$(opt word_lists "true")
WORD_ARGS=(--no-word-lists)
if [ "${WORD_LISTS}" = "true" ]; then
    WORD_ARGS=(--word-lists)
fi
SLOW_CLIENT=$(opt slow_client "false")
SLOW_CLIENT_SECONDS=$(opt slow_client_seconds "3")

VAD_ARGS=(--no-vad)
if [ "${VAD}" = "true" ]; then
    VAD_ARGS=(--vad --vad-silence-seconds "${VAD_SILENCE_SECONDS}" --vad-threshold "${VAD_THRESHOLD}")
fi

EARLY_ARGS=(--no-early-decode)
if [ "${EARLY_DECODE}" = "true" ]; then
    EARLY_ARGS=(--early-decode)
fi
EARLY_ARGS+=(--early-pause-seconds "${EARLY_PAUSE_SECONDS}")
if [ -n "${EARLY_THRESHOLD}" ]; then
    EARLY_ARGS+=(--early-threshold "${EARLY_THRESHOLD}")
fi

SECTION_ARGS=(--no-section-decode)
if [ "${SECTION_DECODE}" = "true" ]; then
    SECTION_ARGS=(--section-decode)
fi
SECTION_ARGS+=(
    --section-min-seconds "${SECTION_MIN_SECONDS}"
    --section-pause-seconds "${SECTION_PAUSE_SECONDS}"
    --section-soft-seconds "${SECTION_SOFT_SECONDS}"
    --section-overlap-seconds "${SECTION_OVERLAP_SECONDS}"
)

RESUME_ARGS=(--no-resume-listening)
if [ "${RESUME_LISTENING}" = "true" ]; then
    RESUME_ARGS=(--resume-listening)
fi

SLOW_ARGS=()
if [ "${SLOW_CLIENT}" = "true" ]; then
    SLOW_ARGS=(--slow-client --slow-client-seconds "${SLOW_CLIENT_SECONDS}")
fi

VOICE_LOCK=$(opt voice_lock "false")
VOICE_LOCK_SAMPLES=$(opt voice_lock_samples "3")
VOICE_LOCK_THRESHOLD=$(opt voice_lock_threshold "0.5")
VOICE_LOCK_RESET=$(opt voice_lock_reset "false")
LOCK_ARGS=(--no-voice-lock)
if [ "${VOICE_LOCK}" = "true" ]; then
    LOCK_ARGS=(--voice-lock --voice-lock-samples "${VOICE_LOCK_SAMPLES}" --voice-lock-threshold "${VOICE_LOCK_THRESHOLD}")
    if [ "${VOICE_LOCK_RESET}" = "true" ]; then
        LOCK_ARGS+=(--voice-lock-reset)
    fi
fi

MODEL_DIR=/data/models
mkdir -p "${MODEL_DIR}"

echo "wyoming-parakeet: variant=${VARIANT} clean_transcript=${CLEAN_TRANSCRIPT} word_lists=${WORD_LISTS} threads=${NUM_THREADS} max_seconds=${MAX_SECONDS} vad=${VAD} vad_silence_seconds=${VAD_SILENCE_SECONDS} vad_threshold=${VAD_THRESHOLD} early_decode=${EARLY_DECODE} early_pause_seconds=${EARLY_PAUSE_SECONDS} early_threshold=${EARLY_THRESHOLD:-auto} section_decode=${SECTION_DECODE} section_min_seconds=${SECTION_MIN_SECONDS} section_pause_seconds=${SECTION_PAUSE_SECONDS} section_soft_seconds=${SECTION_SOFT_SECONDS} section_overlap_seconds=${SECTION_OVERLAP_SECONDS} resume_listening=${RESUME_LISTENING} slow_client=${SLOW_CLIENT} slow_client_seconds=${SLOW_CLIENT_SECONDS} voice_lock=${VOICE_LOCK} voice_lock_samples=${VOICE_LOCK_SAMPLES} voice_lock_threshold=${VOICE_LOCK_THRESHOLD} voice_lock_reset=${VOICE_LOCK_RESET} debug_recordings=${DEBUG_RECORDINGS} debug_dir=/share/parakeet-debug web_port=8099 log_level=${LOG_LEVEL}"
echo "wyoming-parakeet: model_dir=${MODEL_DIR} (arch=$(uname -m))"

exec python3 -m wyoming_parakeet \
    --uri "tcp://0.0.0.0:${PORT}" \
    --model-dir "${MODEL_DIR}" \
    --variant "${VARIANT}" \
    --num-threads "${NUM_THREADS}" \
    --max-seconds "${MAX_SECONDS}" \
    "${CLEAN_ARGS[@]}" \
    "${WORD_ARGS[@]}" \
    --words-file /data/words.json \
    "${VAD_ARGS[@]}" \
    "${EARLY_ARGS[@]}" \
    "${SECTION_ARGS[@]}" \
    "${RESUME_ARGS[@]}" \
    "${SLOW_ARGS[@]}" \
    "${LOCK_ARGS[@]}" \
    --debug-recordings "${DEBUG_RECORDINGS}" \
    --debug-dir /share/parakeet-debug \
    --web-port 8099 \
    --log-level "${LOG_LEVEL}"
