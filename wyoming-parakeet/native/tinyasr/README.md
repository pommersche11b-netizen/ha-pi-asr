# TinyASR library

`libtinyasr.so` is a build of [tinyasr](https://github.com/dkaraush/tinyasr)
(`dkaraush/tinyasr`) at commit `82df8aaa266baacd80f54f80459028dd24e55b31`,
built as a cdylib with the C API (`--features c-api --lib --crate-type cdylib`).

- `x86_64/libtinyasr.so`, `aarch64/libtinyasr.so`: stripped builds for x86_64
  and aarch64, checksums in `SHA256SUMS`.
- Both are built in Debian bookworm (`rust:1-bookworm`) so their glibc symbols
  are no newer than 2.34 (Debian bookworm ships glibc 2.36).
- No `target-cpu` or extra target features are set: the aarch64 build uses the
  NEON baseline only (no dotprod, no i8mm, so it runs on a Cortex-A72), and the
  x86_64 build uses runtime feature detection (AVX/AVX2/AVX-512 only when the
  CPU reports them).
- The upstream crate has no dependencies; the library needs only libc, libm and
  libgcc_s.

At image build time the Dockerfile picks the library for `TARGETARCH`, verifies
its SHA-256 against `SHA256SUMS`, and installs it as
`/usr/local/lib/libtinyasr.so`. The Python wrapper loads it only when
`variant` is `tinyasr`.

Licence: Apache-2.0, see `LICENSE` (upstream's licence text).

Rebuild from any directory on an x86_64 machine with docker available:

```sh
./build.sh /some/output/dir
```

The script clones the commit above and builds both architectures in
`rust:1-bookworm` (the aarch64 build cross-compiles with
`gcc-aarch64-linux-gnu`).
