#!/bin/sh
# Rebuild the tinyasr C library for x86_64 and aarch64.
#
# Usage: ./build.sh <output-dir>
#
# Run from any directory on an x86_64 machine with docker available (the
# aarch64 library is cross-compiled inside the container).  Writes
# <output-dir>/x86_64/libtinyasr.so and <output-dir>/aarch64/libtinyasr.so.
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
    rust:1-bookworm sh -s <<'EOF'
set -eu
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
    gcc-aarch64-linux-gnu libc6-dev-arm64-cross >/dev/null
rustup target add aarch64-unknown-linux-gnu >/dev/null

git clone https://github.com/dkaraush/tinyasr /build/src
git -C /build/src checkout --detach 82df8aaa266baacd80f54f80459028dd24e55b31

cd /build/src
rm -rf /build/bx /build/ba
mkdir -p /build/bx /build/ba

# x86_64: native build, generic target (no AVX2 at compile time; the library
# dispatches at run time).
env CARGO_TARGET_DIR=/build/bx \
    cargo rustc --release --features c-api --lib --crate-type cdylib

# aarch64: cross build with the bookworm arm64 sysroot; generic target (NEON
# baseline only, no dotprod or i8mm).
env CARGO_TARGET_DIR=/build/ba \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
    CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
    AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar \
    cargo rustc --release --features c-api --lib --target aarch64-unknown-linux-gnu \
    --crate-type cdylib

for p in "bx x86_64 strip" "ba aarch64 aarch64-linux-gnu-strip"; do
    set -- $p
    dir=$1 arch=$2 strip=$3
    mkdir -p "/build/out/$arch"
    f="/build/out/$arch/libtinyasr.so"
    if [ "$arch" = "x86_64" ]; then
        cp -L "/build/$dir/release/libtinyasr.so" "$f"
    else
        cp -L "/build/$dir/aarch64-unknown-linux-gnu/release/libtinyasr.so" "$f"
    fi
    "$strip" --strip-unneeded "$f"
    chmod 755 "$f"
done

chown -R "$HOST_UID:$HOST_GID" /build/out
EOF
