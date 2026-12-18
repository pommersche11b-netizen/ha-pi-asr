#!/usr/bin/env bash
# Container entry point for the Wyoming Parakeet ASR add-on.
#
# Reads /data/options.json (written by the HA supervisor), optionally posts a
# Wyoming discovery record once the port is open, then execs the server so it
# becomes PID 1 and receives supervisor signals directly.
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
DEBUG_RECORDINGS=$(opt debug_recordings "0")
CLEAN_TRANSCRIPT=$(opt clean_transcript "true")
CLEAN_ARGS=(--clean-transcript)
if [ "${CLEAN_TRANSCRIPT}" != "true" ]; then
    CLEAN_ARGS=(--no-clean-transcript)
fi
SLOW_CLIENT=$(opt slow_client "false")
SLOW_CLIENT_SECONDS=$(opt slow_client_seconds "3")

VAD_ARGS=(--no-vad)
if [ "${VAD}" = "true" ]; then
    VAD_ARGS=(--vad --vad-silence-seconds "${VAD_SILENCE_SECONDS}" --vad-threshold "${VAD_THRESHOLD}")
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

echo "wyoming-parakeet: variant=${VARIANT} clean_transcript=${CLEAN_TRANSCRIPT} threads=${NUM_THREADS} max_seconds=${MAX_SECONDS} vad=${VAD} vad_silence_seconds=${VAD_SILENCE_SECONDS} vad_threshold=${VAD_THRESHOLD} slow_client=${SLOW_CLIENT} slow_client_seconds=${SLOW_CLIENT_SECONDS} voice_lock=${VOICE_LOCK} voice_lock_samples=${VOICE_LOCK_SAMPLES} voice_lock_threshold=${VOICE_LOCK_THRESHOLD} voice_lock_reset=${VOICE_LOCK_RESET} debug_recordings=${DEBUG_RECORDINGS} debug_dir=/share/parakeet-debug web_port=8099 log_level=${LOG_LEVEL}"
echo "wyoming-parakeet: model_dir=${MODEL_DIR} (arch=$(uname -m))"

# Announce ourselves to the supervisor once the listener is up. Failure is
# logged, never fatal: the user can still add the integration by host:port.
post_discovery() {
    local hostname_or_ip
    hostname_or_ip=$(hostname)
    # No deadline: the first start of a large model downloads and unpacks
    # hundreds of MB, which can take 10+ minutes on a Pi.
    local waited=0
    while true; do
        if python3 - <<'PY'
import socket, sys
sock = socket.socket()
sock.settimeout(1)
sys.exit(0 if sock.connect_ex(("127.0.0.1", 10300)) == 0 else 1)
PY
        then
            curl -sf -X POST \
                -H "Authorization: Bearer ${SUPERVISOR_TOKEN}" \
                -H "Content-Type: application/json" \
                -d "{\"service\":\"wyoming\",\"config\":{\"uri\":\"tcp://${hostname_or_ip}:${PORT}\"}}" \
                http://supervisor/discovery \
                && echo "wyoming-parakeet: discovery posted for ${hostname_or_ip}:${PORT}" \
                || echo "wyoming-parakeet: discovery post failed (non-fatal; add the service manually)"
            return 0
        fi
        sleep 1
        waited=$((waited + 1))
        if [ $((waited % 60)) -eq 0 ]; then
            echo "wyoming-parakeet: waiting for the model to load before announcing to Home Assistant (${waited}s)"
        fi
    done
}

if [ -n "${SUPERVISOR_TOKEN:-}" ]; then
    post_discovery &
else
    echo "wyoming-parakeet: SUPERVISOR_TOKEN unset (standalone mode); skipping discovery"
fi

exec python3 -m wyoming_parakeet \
    --uri "tcp://0.0.0.0:${PORT}" \
    --model-dir "${MODEL_DIR}" \
    --variant "${VARIANT}" \
    --num-threads "${NUM_THREADS}" \
    --max-seconds "${MAX_SECONDS}" \
    "${CLEAN_ARGS[@]}" \
    "${VAD_ARGS[@]}" \
    "${SLOW_ARGS[@]}" \
    "${LOCK_ARGS[@]}" \
    --debug-recordings "${DEBUG_RECORDINGS}" \
    --debug-dir /share/parakeet-debug \
    --web-port 8099 \
    --log-level "${LOG_LEVEL}"
