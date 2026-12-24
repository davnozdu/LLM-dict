# WeSpeaker ResNet34-LM speaker embedding

Model: WeSpeaker, `voxceleb_resnet34_LM`, trained on VoxCeleb.
https://github.com/wenet-e2e/wespeaker
License of the pretrained weights: CC BY 4.0
https://creativecommons.org/licenses/by/4.0/

Source: `onnx/model.onnx` from
https://huggingface.co/onnx-community/wespeaker-voxceleb-resnet34-LM
revision `6a61a1833ff2583aabeba044f5c8221f00b67ceb`,
SHA-256 `3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb`.

Modifications by LLM-dict: weights are stored as float16 and cast back to
float32 at load time (`tools/speaker_export.py`); no training or changes to the
architecture. Result: `model.onnx`,
SHA-256 `9ac3881f444599c6fe7413395d7b1ac1a570af1f663674e13b360a043f8e70b3`.
The model is embedded in the binary; Python is only needed to rebuild it.
