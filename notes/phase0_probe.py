"""Phase 0 probe: confirm sherpa-onnx API + wyoming Info fields, transcribe test WAV."""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import wyoming

MODELS = Path(__file__).resolve().parent.parent / ".cache" / "models"
TDT = MODELS / "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"
CTC = MODELS / "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8"


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        width = w.getsampwidth()
        ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    assert width == 2, width
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    return samples, rate


def main() -> int:
    print("sherpa_onnx", getattr(sherpa_onnx, "__version__", "?"))
    print("wyoming", getattr(wyoming, "__version__", "?"))
    print("from_transducer sig:", inspect.signature(sherpa_onnx.OfflineRecognizer.from_transducer))
    print("from_nemo_ctc sig:", inspect.signature(sherpa_onnx.OfflineRecognizer.from_nemo_ctc))

    from wyoming.info import AsrModel, AsrProgram, Attribution, Info

    print("Attribution", inspect.signature(Attribution))
    print("AsrModel", inspect.signature(AsrModel))
    print("AsrProgram", inspect.signature(AsrProgram))
    print("Info", inspect.signature(Info))

    results = {}
    # TDT
    tdt_enc = TDT / "encoder.int8.onnx"
    tdt_dec = TDT / "decoder.int8.onnx"
    tdt_join = TDT / "joiner.int8.onnx"
    tdt_tok = TDT / "tokens.txt"
    print("TDT files exist:", tdt_enc.exists(), tdt_dec.exists(), tdt_join.exists(), tdt_tok.exists())
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(tdt_enc),
        decoder=str(tdt_dec),
        joiner=str(tdt_join),
        tokens=str(tdt_tok),
        num_threads=2,
        model_type="nemo_transducer",
        decoding_method="greedy_search",
    )
    samples, rate = read_wav(TDT / "test_wavs" / "0.wav")
    s = rec.create_stream()
    s.accept_waveform(rate, samples)
    rec.decode_stream(s)
    print("TDT 0.wav ->", repr(s.result.text))
    results["tdt-int8"] = s.result.text

    # CTC
    ctc_model = CTC / "model.int8.onnx"
    ctc_tok = CTC / "tokens.txt"
    print("CTC files exist:", ctc_model.exists(), ctc_tok.exists())
    rec2 = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(ctc_model), tokens=str(ctc_tok), num_threads=2
    )
    samples2, rate2 = read_wav(CTC / "test_wavs" / "0.wav")
    s2 = rec2.create_stream()
    s2.accept_waveform(rate2, samples2)
    rec2.decode_stream(s2)
    print("CTC 0.wav ->", repr(s2.result.text))
    results["ctc-int8"] = s2.result.text

    print("WAV info:", rate, "Hz", len(samples) / rate, "s")

    ok = all(v.strip() for v in results.values())
    print("GATE:", "PASS" if ok else "FAIL")
    print(json.dumps(results))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
