# Fast-DPDFNet noise suppression

Pretrained weights and DPDFNet architecture: Ceva, Inc.
https://huggingface.co/Ceva-IP/DPDFNet
https://github.com/ceva-ip/DPDFNet

Source: `onnx/baseline.onnx`, revision
`dd6818d00f50c836fed43a6243ebe49116de5964`.
SHA-256: `371d26182aff0e1e0d31354e24c81f79cd57458f5a7dd003fc10a7ebf64255e0`.

Sequence exporter and graph transformations: Suyash Singh, fast-dpdfnet,
revision `87b4d587038bf1c64cc5473da5c1af39cd970329`.
https://github.com/suyash-singh101/fast-dpdfnet

Both projects use Apache-2.0; see LICENSE in this directory.
The adapted exporter lives in tools/dpdfnet_export. Modifications by LLM-dict:
updated convolution initializer names and packed grouped linear weights to
support the pinned Ceva checkpoint; retained only required graph optimization
passes. The model was re-exported for 100 ms sequence chunks and per-channel
INT8 recurrent weights. No training or changes to the learned architecture.

src/denoise.rs implements streaming DSP, state management and inference in Rust
based on fast-dpdfnet's streamer.py and dsp.py: float32 FFT, sparse ERB filters,
reusable FFT plans, one ONNX CPU thread, bounded background queue, final delay
compensation and fallback to original PCM. The model is embedded in the binary;
Python is only required to rebuild/verify the model.
