# Patched transcribe.cpp 0.6.0 library

`transcribe.cpp` 0.6.0 rejects Q2_K and Q3_K weights when a model is loaded,
although ggml supports both quantisation types. The patch
`allow-small-quants.patch` adds them to the list of linear quantisation types
that the loader accepts. It touches one line in `src/transcribe-weights-util.h`.
Nothing else is changed.

The library files are a build of transcribe.cpp 0.6.0
(`handy-computer/transcribe.cpp`, commit `fcdf11ce393741db1bf7a84c9d3b6d74c6684866`)
with that patch applied:

- `x86_64/libtranscribe.so`, `aarch64/libtranscribe.so`: the patched builds,
  checksums in `SHA256SUMS`.
- `UPSTREAM_SHA256SUMS`: checksums of the unpatched files in the official
  `transcribe-cpp-native` 0.6.0 wheels for the same architectures.

At image build time `install.sh` checks both hashes and replaces
`transcribe_cpp_native/_native/libtranscribe.so` inside the installed wheel. It
writes `libtranscribe.patched` (the installed file's SHA-256) beside it, and
refuses to run if the file it finds is not the expected 0.6.0 original.

Licence: MIT, see `LICENSE` (transcribe.cpp's own licence text).

Rebuild from any directory on an x86_64 machine with docker available:

```sh
./build.sh /some/output/dir
```

The script clones the commit above, applies `allow-small-quants.patch`, and
builds both architectures in `python:3.11-slim-bookworm`. Compare the
`SHA256SUMS` hashes after rebuilding if the toolchain changed.

This folder can be removed once upstream transcribe.cpp accepts Q2_K and Q3_K
weights.
