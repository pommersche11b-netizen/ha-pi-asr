#!/bin/sh
# Rebuild the patched transcribe.cpp library for x86_64 and aarch64.
#
# Usage: ./build.sh <output-dir>
#
# Run from any directory on an x86_64 machine with docker available (the
# aarch64 build cross-compiles inside the container).  Writes
# <output-dir>/x86_64/libtranscribe.so and <output-dir>/aarch64/libtranscribe.so.
set -eu

if [ "$#" -ne 1 ]; then
    echo "usage: $0 <output-dir>" >&2
    exit 2
fi

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=$1
case "$out" in
    /*) ;;
    *) out="$(pwd)/$out" ;;
esac
mkdir -p "$out"

docker run --rm -i \
    -e HOST_UID="$(id -u)" \
    -e HOST_GID="$(id -g)" \
    -v "$here":/build/native:ro \
    -v "$out":/build/out \
    python:3.11-slim-bookworm sh -s <<'EOF'
set -eu
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
    cmake ninja-build g++ git python3 patchelf crossbuild-essential-arm64 >/dev/null

git clone https://github.com/handy-computer/transcribe.cpp /build/src
git -C /build/src checkout --detach fcdf11ce393741db1bf7a84c9d3b6d74c6684866
if [ -f /build/src/.gitmodules ]; then
    git -C /build/src submodule update --init --recursive
fi
git -C /build/src apply /build/native/allow-small-quants.patch

c="-G Ninja -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_BUILD_SHARED=ON -DTRANSCRIBE_GGML_BACKEND_DL=ON -DTRANSCRIBE_VULKAN=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DTRANSCRIBE_X86_CONSERVATIVE=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DTRANSCRIBE_BUILD_TESTS=OFF -DTRANSCRIBE_BUILD_EXAMPLES=OFF"
rm -rf /build/bx /build/ba
mkdir -p /build/bx /build/ba

cmake -S /build/src -B /build/bx $c >/dev/null
cmake --build /build/bx -j"$(nproc)" --target transcribe
cmake -S /build/src -B /build/ba $c -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ >/dev/null
cmake --build /build/ba -j"$(nproc)" --target transcribe

for p in "bx x86_64 strip" "ba aarch64 aarch64-linux-gnu-strip"; do
    set -- $p
    dir=$1 arch=$2 strip=$3
    mkdir -p "/build/out/$arch"
    f="/build/out/$arch/libtranscribe.so"
    cp -L "/build/$dir/src/libtranscribe.so" "$f"
    "$strip" --strip-unneeded "$f"
    patchelf --set-soname libtranscribe.so "$f"
    patchelf --replace-needed libggml.so.1 libggml.so "$f"
    patchelf --replace-needed libggml-base.so.1 libggml-base.so "$f"
    patchelf --set-rpath '$ORIGIN' "$f"
done

chown -R "$HOST_UID:$HOST_GID" /build/out
EOF
