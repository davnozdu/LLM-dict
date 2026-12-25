#!/usr/bin/env python3
"""Generate Rust/Python parity fixtures using pinned fast-dpdfnet reference code.

Requires numpy + onnxruntime; optionally pass a 16 kHz mono PCM16 WAV.
  python3 tools/verify_denoise.py [input.wav]
  DENOISE_FIXTURE_DIR=target/denoise-parity cargo test --bin llm-dict \
      denoise::tests::matches_python_reference -- --ignored --nocapture
The comparison is on float PCM before WAV quantization, including tail flush.
"""
from pathlib import Path
import sys
import urllib.request
import wave
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REV = "87b4d587038bf1c64cc5473da5c1af39cd970329"
CACHE = ROOT / "target" / "denoise-reference" / "fast_dpdfnet"
# Overlap-add (160) plus the model look-ahead (640): upstream Ceva code drops
# win_len * 2 = 640 samples after a centered ISTFT.
DELAY = 800
OUT = ROOT / "target" / "denoise-parity"


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "__init__.py").touch()
    for name in ("dsp.py", "streamer.py"):
        path = CACHE / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/suyash-singh101/fast-dpdfnet/{REV}/src/fast_dpdfnet/{name}"
            with urllib.request.urlopen(url, timeout=30) as response:
                path.write_bytes(response.read())
    sys.path.insert(0, str(CACHE.parent))
    from fast_dpdfnet.streamer import FastDPDFNet
    if len(sys.argv) > 1:
        with wave.open(sys.argv[1]) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
            # Same normalization as audio::read_wav.
            x = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768
    else:
        rng = np.random.default_rng(42)
        t = np.arange(160007, dtype=np.float32) / 16000
        x = (0.25 * np.sin(2*np.pi*143*t) + 0.1 * np.sin(2*np.pi*286*t)
             + rng.normal(0, 0.04, len(t))).astype(np.float32)
    engine = FastDPDFNet(ROOT / "assets" / "denoise" / "model.onnx")
    state = engine.create_stream()
    padded = np.pad(x, (0, (len(x)+DELAY+1599)//1600*1600-len(x)))
    parts = [engine.process_chunk(padded[i:i+1600], state) for i in range(0,len(padded),1600)]
    expected = np.concatenate(parts)[DELAY:DELAY+len(x)]
    OUT.mkdir(parents=True, exist_ok=True)
    x.astype('<f4').tofile(OUT / 'input.f32')
    expected.astype('<f4').tofile(OUT / 'expected.f32')
    print(f"Fixtures: {OUT}, {len(x)} samples")


if __name__ == '__main__':
    main()
