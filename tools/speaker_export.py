"""Ужимает ONNX-модель отпечатка голоса вдвое: веса хранятся в fp16.

Перед каждым весом ставится Cast в fp32, ONNX Runtime сворачивает его при
загрузке, поэтому счёт остаётся в fp32, а int8 здесь не годится: ConvInteger
для этой модели в ONNX Runtime не реализован.

python tools/speaker_export.py model.onnx assets/speaker/model.onnx
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

model = onnx.load(sys.argv[1])
graph = model.graph
casts = []
for tensor in list(graph.initializer):
    if tensor.data_type != TensorProto.FLOAT:
        continue
    values = numpy_helper.to_array(tensor)
    if values.size < 64 or np.abs(values).max() > 60000:
        continue
    name = tensor.name
    half = numpy_helper.from_array(values.astype(np.float16), name + "_fp16")
    graph.initializer.remove(tensor)
    graph.initializer.append(half)
    casts.append(helper.make_node("Cast", [half.name], [name], to=TensorProto.FLOAT))
for node in reversed(casts):
    graph.node.insert(0, node)
onnx.checker.check_model(model)
onnx.save(model, sys.argv[2])
