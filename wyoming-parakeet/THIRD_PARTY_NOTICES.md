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

## Models for optional features

| Used for | Model | Licence | Source |
|---|---|---|---|
| `vad` (voice activity detection) | Silero VAD | MIT: [`LICENSE`](https://github.com/snakers4/silero-vad/blob/master/LICENSE) (© Silero Team); no NOTICE file | [snakers4/silero-vad](https://github.com/snakers4/silero-vad), downloaded as `silero_vad.onnx` from the [sherpa-onnx `asr-models` release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) |
| `voice_lock` (speaker check) | 3D-Speaker CAM++ (`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`) | Apache-2.0: [`LICENSE`](https://github.com/modelscope/3D-Speaker/blob/main/LICENSE); the [ModelScope model page](https://modelscope.cn/models/iic/speech_campplus_sv_en_voxceleb_16k) also lists Apache License 2.0; no NOTICE file | [modelscope/3D-Speaker](https://github.com/modelscope/3D-Speaker), downloaded from the [sherpa-onnx `speaker-recongition-models` release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) |

## Runtime libraries (installed from `requirements.txt`)

| Package | Licence |
|---|---|
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 2.0.4 | Apache-2.0: [`LICENSE`](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/LICENSE); no NOTICE file |
| [wyoming](https://github.com/OHF-Voice/wyoming) 1.12.0 | MIT: [`LICENSE.md`](https://github.com/OHF-Voice/wyoming/blob/v1.12.0/LICENSE.md) (© 2023 Michael Hansen) |
| [NumPy](https://github.com/numpy/numpy) 2.4.6 | BSD-3-Clause and bundled components: [`LICENSE.txt`](https://github.com/numpy/numpy/blob/v2.4.6/LICENSE.txt) |

Each wheel also carries its own licence files in its `*.dist-info` directory.
