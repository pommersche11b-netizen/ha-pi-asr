# Third-party licences and notices

This add-on does not ship any model. Models are downloaded on first start from the
sources below, each pinned by SHA-256 (and, for Hugging Face file sets, by commit). This
page links every licence and notice file those sources publish. Where a source publishes
no NOTICE file, it says so.


Licence of this add-on's own code: MIT, see [`LICENSE`](https://github.com/pommersche11b-netizen/ha-pi-asr/blob/main/LICENSE).

## Speech-to-text models (the `variant` option)

### NVIDIA Parakeet and Canary (CC-BY-4.0)

| `variant` | Model | Model card | Converted for sherpa-onnx by |
|---|---|---|---|
| `tdt-int8`, `tdt-fp32` | Parakeet TDT-CTC 110M (transducer) | [nvidia/parakeet-tdt_ctc-110m](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) | [k2-fsa/sherpa-onnx `asr-models` release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) |
| `ctc-int8`, `ctc-fp32` | Parakeet TDT-CTC 110M (CTC) | [nvidia/parakeet-tdt_ctc-110m](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) | the same release |
| `parakeet-v3-int8` | Parakeet TDT 0.6B v3 | [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | the same release |
| `canary-int8` | Canary 180M Flash | [nvidia/canary-180m-flash](https://huggingface.co/nvidia/canary-180m-flash) | the same release |

- Licence: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/legalcode)
  ([summary](https://creativecommons.org/licenses/by/4.0/)). The model cards state the licence in
  their metadata and text; the repositories contain no separate licence or NOTICE file.
- Attribution: models © NVIDIA Corporation, from the NVIDIA NeMo project.
- Changes: the weights were exported to ONNX and, for the `-int8` variants, quantised to
  8 bit by the sherpa-onnx project. This add-on does not modify them further.

### NVIDIA Nemotron Speech Streaming 0.6B (NVIDIA Open Model License)

| `variant` | Model | Model card |
|---|---|---|
| `nemotron-int8` | Nemotron Speech Streaming 0.6B, 560 ms chunks | [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) |

- Licence: [NVIDIA Open Model License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
  The model card links it as its governing terms; the repository has no separate licence or
  NOTICE file.
- Notice: Licensed by NVIDIA Corporation under the NVIDIA Open Model License.
- Changes: exported to ONNX and quantised to 8 bit by the sherpa-onnx project.

### Cohere Transcribe 2.0 Nano (Apache-2.0)

| `variant` | Files downloaded | Model card |
|---|---|---|
| `cohere-nano-int8` | [Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8](https://huggingface.co/Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8/tree/9bff1a1247b6d156ed361deecbebbc644faeba79) (pinned commit `9bff1a1`) | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) |

- Licence of the conversion (Apache-2.0):
  [`LICENSE`](https://huggingface.co/Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8/blob/9bff1a1247b6d156ed361deecbebbc644faeba79/LICENSE)
- Both files are also saved next to the model on first download, as
  `LICENSE` and `NOTICE.md` in its directory under `/data/models`.
- Notice file of the conversion:
  [`NOTICE.md`](https://huggingface.co/Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8/blob/9bff1a1247b6d156ed361deecbebbc644faeba79/NOTICE.md).
  It credits the original model to Cohere / Cohere Labs and the ONNX export and int8
  quantisation to [investguy](https://huggingface.co/investguy/cohere-transcribe-2.0-nano-int8-onnx),
  and lists Sporer's changes (wrapping the graphs in the sherpa-onnx interface, adding
  metadata and the tokenizer's `tokens.txt`; no weight was modified).
- Licence of the export it derives from (Apache-2.0):
  [investguy `LICENSE`](https://huggingface.co/investguy/cohere-transcribe-2.0-nano-int8-onnx/blob/main/LICENSE)
- Licence of the original model (Apache-2.0): stated in the
  [CohereLabs model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
  ("governed by an Apache 2.0 license"); the repository publishes no NOTICE file.
- Licence text: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0.txt)

### Cohere Transcribe 2.0 Nano, GGUF (4, 3 and 2 bit, Apache-2.0)

| `variant` | Files downloaded | Converted by |
|---|---|---|
| `cohere-nano-q4km` | [handy-computer/cohere-transcribe-2.0-nano-gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/tree/e964315c3683c5c767418452ccce0819f455ac11) (pinned commit `e964315`) | the transcribe.cpp authors |
| `cohere-nano-q4ks` | [stridell/cohere-transcribe-2.0-nano-calibrated-GGUF](https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF/tree/d2566ed5d4be81ac640858cef226563ffde21699) (pinned commit `d2566ed`) | a community conversion, calibrated on English only |
| `cohere-nano-q3km` | [stridell/cohere-transcribe-2.0-nano-calibrated-GGUF](https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF/tree/d2566ed5d4be81ac640858cef226563ffde21699) (pinned commit `d2566ed`) | a community conversion, calibrated on English only |
| `cohere-nano-q3ks` | [stridell/cohere-transcribe-2.0-nano-calibrated-GGUF](https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF/tree/d2566ed5d4be81ac640858cef226563ffde21699) (pinned commit `d2566ed`) | a community conversion, calibrated on English only |
| `cohere-nano-q2k` | [stridell/cohere-transcribe-2.0-nano-calibrated-GGUF](https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF/tree/d2566ed5d4be81ac640858cef226563ffde21699) (pinned commit `d2566ed`) | a community conversion, calibrated on English only |

- Original model: © Cohere / Cohere Labs, Apache-2.0, same model card as above.
- Licence of the conversions (Apache-2.0): the README of each repository states the
  licence and links the original: [handy-computer README](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/blob/e964315c3683c5c767418452ccce0819f455ac11/README.md)
  and [stridell README](https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF/blob/d2566ed5d4be81ac640858cef226563ffde21699/README.md).
  Neither repository publishes a separate NOTICE file.
- Changes: the weights were converted to GGUF and quantised to 4, 3 or 2 bit. `cohere-nano-q4km`
  is the transcribe.cpp authors' conversion; the four calibrated `stridell` files (`q4ks`,
  `q3km`, `q3ks`, `q2k`) additionally used calibration data and were calibrated on English
  only. This add-on does not modify them further.
- Licence text: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0.txt)

### Cohere Transcribe 2.0 (2B), GGUF (Apache-2.0)

| `variant` | Files downloaded | Model card |
|---|---|---|
| `cohere-2b-q4km` | [handy-computer/cohere-transcribe-2.0-gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/tree/c5ee570b152bafdede71a08da15a10526d889209) (pinned commit `c5ee570`, `cohere-transcribe-2.0-Q4_K_M.gguf`) | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) |

- Original model: © Cohere / Cohere Labs, Apache-2.0.
- Licence of the conversion (Apache-2.0): the
  [handy-computer README](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/blob/c5ee570b152bafdede71a08da15a10526d889209/README.md)
  states the licence; the repository publishes no separate NOTICE file.
- Changes: the weights were converted to GGUF and quantised to Q4_K_M by the transcribe.cpp
  authors. This add-on does not modify them further.
- Licence text: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0.txt)

### Telegram TinyASR (Apache-2.0)

| `variant` | Files downloaded | Library | Model source |
|---|---|---|---|
| `tinyasr` | `models/` at commit `688bb32`: `en-ru-uk.tzf.gz`, `fr-de.tzf.gz`, `en-es-it-pt.tzf.gz`, `silero_vad.onnx.gz` | [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr/tree/82df8aaa266baacd80f54f80459028dd24e55b31) at commit `82df8aa` | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR/tree/688bb321efd4609a4ff1378647faba0a6ce4e48e) |

- Licence of the models and library (Apache-2.0):
  [`LICENSE`](https://github.com/dkaraush/tinyasr/blob/82df8aaa266baacd80f54f80459028dd24e55b31/LICENSE);
  the repositories publish no separate NOTICE file. The model packs are downloaded gzipped
  and unpacked on first start; the add-on does not modify them.
- The model packs include a Silero VAD ONNX file (MIT, © Silero Team; see the
  [Silero VAD licence](https://github.com/snakers4/silero-vad/blob/master/LICENSE)) for the
  library's internal speech detection; the add-on uses its own VAD copy separately.
- The library source is compiled into `libtinyasr.so` for x86_64 and aarch64 in this add-on's
  image; source, build script and licence are in `native/tinyasr/`.
- Licence text: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0.txt)

## Models for optional features

| Used for | Model | Licence | Source |
|---|---|---|---|
| `vad` (voice activity detection) | Silero VAD | MIT: [`LICENSE`](https://github.com/snakers4/silero-vad/blob/master/LICENSE) (© Silero Team); no NOTICE file | [snakers4/silero-vad](https://github.com/snakers4/silero-vad), downloaded as `silero_vad.onnx` from the [sherpa-onnx `asr-models` release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) |
| `voice_lock` (speaker check) | 3D-Speaker CAM++ (`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`) | Apache-2.0: [`LICENSE`](https://github.com/modelscope/3D-Speaker/blob/main/LICENSE); the [ModelScope model page](https://modelscope.cn/models/iic/speech_campplus_sv_en_voxceleb_16k) also lists Apache License 2.0; no NOTICE file | [modelscope/3D-Speaker](https://github.com/modelscope/3D-Speaker), downloaded from the [sherpa-onnx `speaker-recongition-models` release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) |

## Runtime libraries (installed from `requirements.txt`)

| Package | Licence |
|---|---|
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 2.0.4 | Apache-2.0: [`LICENSE`](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/LICENSE); no NOTICE file |
| [transcribe-cpp](https://pypi.org/project/transcribe-cpp/0.6.0/) 0.6.0 (with `transcribe-cpp-native`) | MIT: [`LICENSE`](https://github.com/handy-computer/transcribe.cpp/blob/main/LICENSE) (© 2026 The transcribe.cpp authors); this add-on's image replaces the wheel's `libtranscribe.so` with a modified build of 0.6.0 (accepts Q2_K and Q3_K weights; source, patch and licence in [`native/transcribe-cpp`](https://github.com/pommersche11b-netizen/ha-pi-asr/tree/main/wyoming-parakeet/native/transcribe-cpp)); the wheel bundles [`ggml`](https://github.com/ggml-org/ggml) (MIT, © 2023–2026 The ggml authors), [`miniz`](https://github.com/richgel999/miniz) (MIT, © 2013-2014 RAD Game Tools and Valve Software, © 2010-2014 Rich Geldreich) and [`Silero VAD`](https://github.com/snakers4/silero-vad) (MIT, © Silero Team), each with its licence file in the `dist-info` directory |
| [wyoming](https://github.com/OHF-Voice/wyoming) 1.12.0 | MIT: [`LICENSE.md`](https://github.com/OHF-Voice/wyoming/blob/v1.12.0/LICENSE.md) (© 2023 Michael Hansen) |
| [NumPy](https://github.com/numpy/numpy) 2.4.6 | BSD-3-Clause and bundled components: [`LICENSE.txt`](https://github.com/numpy/numpy/blob/v2.4.6/LICENSE.txt) |
| [tinyasr](https://github.com/dkaraush/tinyasr/tree/82df8aaa266baacd80f54f80459028dd24e55b31) (compiled into `libtinyasr.so`) | Apache-2.0: [`LICENSE`](https://github.com/dkaraush/tinyasr/blob/82df8aaa266baacd80f54f80459028dd24e55b31/LICENSE); no NOTICE file; build script and licence in [`native/tinyasr`](https://github.com/pommersche11b-netizen/ha-pi-asr/tree/main/wyoming-parakeet/native/tinyasr) |

Each wheel also carries its own licence files in its `*.dist-info` directory.

The GGUF variants run through transcribe.cpp, a C/C++ transcription library on ggml
([repository](https://github.com/handy-computer/transcribe.cpp), MIT). It ships prebuilt
wheels for Linux (aarch64 and x86_64) and macOS. This add-on loads only its CPU backend,
and its image carries a modified build of the 0.6.0 library (the upstream patch adds
Q2_K and Q3_K support); see `native/transcribe-cpp/` for the patch, the builds and the
licence.
