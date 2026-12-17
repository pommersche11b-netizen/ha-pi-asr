# Wyoming Parakeet ASR add-on.
#
# A plain Dockerfile add-on (no S6 / $BUILD_FROM base image): HA builds this
# locally on the target architecture, and every dependency is a prebuilt wheel,
# so the build is just a pip install.  sherpa-onnx ships manylinux aarch64 and
# x86_64 wheels, so no compiler or ONNX runtime build is needed.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/venv \
    PATH="/venv/bin:${PATH}"

# jq reads /data/options.json, curl posts Wyoming discovery to the supervisor.
RUN apt-get update \
    && apt-get install -y --no-install-recommends jq curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN python -m venv "${VIRTUAL_ENV}" \
    && "${VIRTUAL_ENV}/bin/pip" install --upgrade pip \
    && "${VIRTUAL_ENV}/bin/pip" install -r requirements.txt

COPY wyoming_parakeet ./wyoming_parakeet
COPY THIRD_PARTY_NOTICES.md ./THIRD_PARTY_NOTICES.md
COPY run.sh /run.sh
RUN chmod +x /run.sh

EXPOSE 10300

CMD ["/run.sh"]
