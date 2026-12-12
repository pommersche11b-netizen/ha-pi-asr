# Deviations from SPEC

Each entry: what the SPEC said, what reality is, and what the code does.

## D1 — Model archive internal file names (SPEC §3)

SPEC said the exact names must be read from the extracted archive during Phase 0.
Ground truth (verified Phase 0):

- TDT int8: `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`.
- CTC int8: single `model.int8.onnx`, `tokens.txt`.

`models.py` locates files by glob (`encoder*.onnx`, `decoder*.onnx`, `joiner*.onnx`,
`model*.onnx`), preferring `*.int8.onnx` for int8 variants, and asserts presence at load
time, so fp32 variants (single non-int8 `.onnx` per component) resolve without a hardcoded name.

## D2 — sherpa-onnx API names (SPEC §3)

SPEC's `from_transducer(..., model_type="nemo_transducer", decoding_method="greedy_search")`
and `from_nemo_ctc(model=, tokens=)` are correct for **sherpa-onnx 2.0.4**. No rename was
needed; the pins are `sherpa-onnx==2.0.4`, `wyoming==1.12.0`, `numpy==2.4.6`.

## D3 — wyoming Info construction (SPEC §4)

SPEC allowed a raw `Event` fallback. Not needed: wyoming 1.12.0 exposes
`Info/AsrProgram/AsrModel/Attribution` (incl. `supports_transcript_streaming`), so the
typed objects are used and serialised via `.event()`.

## D4 — Add-on base image / no `image:` key (SPEC §6)

SPEC mandates `python:3.11-slim-bookworm` with HA building the Dockerfile locally and no
`image:` key in v0.1. Kept as specified (this is a plain Dockerfile add-on, not an
S6/`$BUILD_FROM` base-image add-on like the moonshine reference).

Corollary: the reference repo's S6 overlay, `$BUILD_FROM`, `build.yaml`, host-network and
MQTT conventions were deliberately NOT copied. SPEC §6 defines a plain Dockerfile add-on
with `init: false`, a single published port, and Wyoming discovery via the supervisor HTTP
API. The moonshine repo was consulted only for shape (folder layout, run.sh style, jq
options parsing).

## D5 — arm64 verification not performed (Phase 4.2)

BUILD_PLAN allowed `docker run --privileged --rm tonistiigi/binfmt --install arm64` when
"permitted". No `qemu-aarch64` handler is registered on this host, and registering one is a
privileged container plus a kernel binfmt write, i.e. a permissions escalation. Under the
standing rule that security/permission escalations are hard stops, this was skipped and
recorded instead. Substitute evidence: every pinned dependency resolves to a published
aarch64 cp311 wheel (`pip download --platform ...aarch64`, see notes/phase4.md §4), so the
Pi build needs no compiler. The arm64 image itself is unverified here; the user can build
it on the Pi with the add-on store or `docker buildx` on an arm64 host.

## D6 — Test-driven change to `_extract` (archive top-level directory)

The first implementation assumed the bz2's single top-level directory is named exactly like
the archive stem. Real archives satisfy this, but a fake archive in the unit test did not,
which surfaced the brittleness. `_extract` now accepts any single top-level directory and
installs it under the variant stem, so a renamed upstream archive does not break
`ensure_model`'s lookup contract. Behaviour for the real archives is unchanged.

## D7 — Local add-on config checker instead of the official linter

`ghcr.io/frenck/action-addon-linter` is a GitHub Action wrapper requiring a repo, network
and GH context, which BUILD_PLAN anticipates ("or a local schema check"). `scripts/
check_addon_config.py` implements the subset HA actually validates for this add-on,
including rejecting unknown keys and requiring the files HA expects beside config.yaml.
