#!/usr/bin/env python3
"""Rebuild the bundled Fast-DPDFNet model (build-time Python only).

Requires Python >=3.9, numpy, torch, onnx and onnxruntime.
  python3 tools/export_denoise.py
Source weights and adapted exporter revisions are pinned; no training.
"""
from pathlib import Path
import hashlib
import tempfile
import urllib.request
from dpdfnet_export.batched_export import export_batched_baseline

ROOT = Path(__file__).resolve().parents[1]
REV = "dd6818d00f50c836fed43a6243ebe49116de5964"
URL = f"https://huggingface.co/Ceva-IP/DPDFNet/resolve/{REV}/onnx/baseline.onnx"
SOURCE_SHA256 = "371d26182aff0e1e0d31354e24c81f79cd57458f5a7dd003fc10a7ebf64255e0"
SOURCE = ROOT / "target" / "denoise-export" / "baseline.onnx"


def main():
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        SOURCE.write_bytes(data)
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Source weights checksum mismatch: {SOURCE}")
    import torch
    torch.manual_seed(0)
    output = ROOT / "assets" / "denoise" / "model.onnx"
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "model.onnx"
        export_batched_baseline(SOURCE, staged, fixed_t_qint8=10)
        staged.replace(output)
    print(f"{output}: {output.stat().st_size} bytes")
    print(f"source sha256: {hashlib.sha256(SOURCE.read_bytes()).hexdigest()}")
    print(f"output sha256: {hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
