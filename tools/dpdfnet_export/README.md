Adapted from fast-dpdfnet (Suyash Singh), Apache-2.0, revision
87b4d587038bf1c64cc5473da5c1af39cd970329.

See ../../assets/denoise/NOTICE.md for provenance, source weights and modifications.
Only tools/export_denoise.py uses this package; the shipped application uses Rust.

Tested export environment: Python 3.9, numpy 2.0.2, torch 2.8.0,
onnx 1.19.1, onnxruntime 1.19.2. Changes to these packages can change the
serialized graph; verify the output against the Python reference after export.
