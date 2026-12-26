# Wyoming Parakeet ASR add-on.
#
# A plain Dockerfile add-on (no S6 / $BUILD_FROM base image): HA builds this
# locally on the target architecture, and every dependency is a prebuilt wheel.
# sherpa-onnx and transcribe-cpp ship manylinux aarch64 and x86_64 wheels, so no
# compiler or native build is needed; the build only installs those wheels and
# swaps in our patched transcribe.cpp library (see native/transcribe-cpp).
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/venv \
    PATH="/venv/bin:${PATH}"

# jq reads /data/options.json.
RUN apt-get update \
    && apt-get install -y --no-install-recommends jq \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
COPY native/transcribe-cpp /usr/src/transcribe-cpp
# transcribe-cpp's Vulkan backend module is never used (the code forces the CPU
# backend) and weighs 40+ MB on x86_64; drop it in the same layer.  The library
# loads and decodes fine without it.
RUN python -m venv "${VIRTUAL_ENV}" \
    && "${VIRTUAL_ENV}/bin/pip" install -r requirements.txt \
    && sh /usr/src/transcribe-cpp/install.sh \
        "$("${VIRTUAL_ENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')" \
    && rm -rf /usr/src/transcribe-cpp \
    && find "${VIRTUAL_ENV}/lib" -path '*/transcribe_cpp_native/_native/libggml-vulkan.so' -delete

COPY wyoming_parakeet ./wyoming_parakeet
COPY THIRD_PARTY_NOTICES.md ./THIRD_PARTY_NOTICES.md
COPY run.sh /run.sh
RUN chmod +x /run.sh

EXPOSE 10300

CMD ["/run.sh"]
