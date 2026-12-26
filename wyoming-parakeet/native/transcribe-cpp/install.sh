#!/bin/sh
# Replace the transcribe.cpp library inside an installed transcribe-cpp wheel
# with our patched build (adds Q2_K and Q3_K support).
#
# Usage: install.sh <site-packages-dir>
set -eu

if [ "$#" -ne 1 ]; then
    echo "usage: $0 <site-packages-dir>" >&2
    exit 2
fi

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
site=$1
native="$site/transcribe_cpp_native/_native"
target="$native/libtranscribe.so"
marker="$native/libtranscribe.patched"

case "$(uname -m)" in
    x86_64) arch=x86_64 ;;
    aarch64) arch=aarch64 ;;
    *)
        echo "install.sh: unsupported architecture: $(uname -m)" >&2
        exit 1
        ;;
esac

lookup() {  # lookup <sums-file> <path>
    while read -r hash path; do
        if [ "$path" = "$2" ]; then
            printf '%s\n' "$hash"
            return 0
        fi
    done < "$1"
    return 1
}

shipped="$here/$arch/libtranscribe.so"
want=$(lookup "$here/SHA256SUMS" "$arch/libtranscribe.so") || {
    echo "install.sh: no checksum for $arch/libtranscribe.so in SHA256SUMS" >&2
    exit 1
}
original=$(lookup "$here/UPSTREAM_SHA256SUMS" "$arch/libtranscribe.so") || {
    echo "install.sh: no checksum for $arch/libtranscribe.so in UPSTREAM_SHA256SUMS" >&2
    exit 1
}

if [ ! -f "$shipped" ]; then
    echo "install.sh: missing patched library: $shipped" >&2
    exit 1
fi
got=$(sha256sum "$shipped")
got=${got%% *}
if [ "$got" != "$want" ]; then
    echo "install.sh: $shipped has SHA-256 $got, expected $want" >&2
    exit 1
fi

if [ ! -f "$target" ]; then
    echo "install.sh: transcribe.cpp library not found: $target" >&2
    exit 1
fi
got=$(sha256sum "$target")
got=${got%% *}
if [ "$got" != "$original" ]; then
    echo "install.sh: unexpected $target: SHA-256 $got, expected $original" >&2
    exit 1
fi

cp "$shipped" "$target"
chmod 755 "$target"
printf '%s\n' "$want" > "$marker"
echo "install.sh: installed patched libtranscribe.so ($arch, $want)"
