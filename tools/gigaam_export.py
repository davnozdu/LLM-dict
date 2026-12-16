#!/usr/bin/env python3
"""Переводит GigaAM v4 e2e RNN-T из ONNX в файл весов для движка native/gigaam.

    python3 tools/gigaam_export.py <папка модели> <выход.bin>

В папке должны лежать v4_rnnt_encoder.int8.onnx, v4_rnnt_e2e_decoder.int8.onnx и
v4_rnnt_e2e_joint.int8.onnx, рядом с ними — assets/gigaam_v3.onnx (препроцессор)
этого репозитория. Нужны пакеты onnx и numpy.

Архитектура — ZapformerEncoder из salute-developers/GigaAM (gigaam/encoder.py).
Константы, которые экспорт в ONNX свернул в числа (residual_scales, input_scale,
масштаб OrthogonalLinear), достаются из графа по месту использования.

Формат файла (все числа little-endian):
  "GAMC", u32 версия, u32 число тензоров, u32 0,
  записи по 96 байт: имя[64], u32 dtype, u32 ndim, u32 shape[2], u64 offset, u64 nbytes,
  данные с выравниванием на 64 байта.
dtype 0 — float32; dtype 1 — int8-матрица [out][in], за ней float scale[out] и
float zero[out]: y = scale * (sum(x * w) - zero * sum(x)). Квантованные веса ONNX
(uint8 с нулевой точкой на столбец) переводятся сдвигом на 128 без потерь.
"""
import os
import struct
import sys
from collections import defaultdict

import numpy as np
import onnx
from onnx import numpy_helper

F32, I8 = 0, 1


class Graph:
    def __init__(self, path):
        self.model = onnx.load(path)
        self.g = self.model.graph
        self.init = {t.name: numpy_helper.to_array(t) for t in self.g.initializer}
        self.cons = defaultdict(list)
        self.prod = {}
        for n in self.g.node:
            for i in n.input:
                self.cons[i].append(n)
            for o in n.output:
                self.prod[o] = n

    def users(self, name, op=None):
        return [n for n in self.cons[name] if op is None or n.op_type == op]

    def scalar_of(self, node):
        """Скалярный множитель узла Mul, если он есть среди инициализаторов."""
        for i in node.input:
            if i in self.init and self.init[i].size == 1:
                return float(self.init[i].reshape(-1)[0])
        return None


def quantized_linears(gr):
    """Все MatMulInteger: имя модуля (по смещению) -> (int8 [out][in], scale, zero, bias)."""
    out = {}
    order = []
    for n in gr.g.node:
        if n.op_type != "MatMulInteger":
            continue
        wq = gr.init[n.input[1]].astype(np.int32)  # [in][out] uint8
        wz = gr.init[n.input[3]].astype(np.int32).reshape(-1)  # [out]
        # Масштаб веса: второй множитель Mul с масштабом активации.
        scale_name = n.input[1].replace("_quantized", "_scale")
        ws = gr.init[scale_name].astype(np.float32).reshape(-1)
        # Смещение: Cast -> Mul -> Add(bias).
        cur, bias_name = n.output[0], None
        for _ in range(4):
            nxt = [c for c in gr.cons[cur] if c.op_type in ("Cast", "Mul", "Add")]
            if not nxt:
                break
            c = nxt[0]
            if c.op_type == "Add":
                b = [x for x in c.input if x in gr.init]
                bias_name = b[0] if b else None
                break
            cur = c.output[0]
        assert bias_name, f"нет смещения у {n.name}"
        name = bias_name[: -len(".bias")] if bias_name.endswith(".bias") else bias_name
        w8 = (wq - 128).T.astype(np.int8)  # [out][in], точно
        zero = (wz - 128).astype(np.float32)
        out[name] = (np.ascontiguousarray(w8), ws, zero, gr.init[bias_name].astype(np.float32).reshape(-1))
        order.append(name)
    return out, order


class Writer:
    def __init__(self):
        self.items = []

    def f32(self, name, a):
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
        self.items.append((name, F32, a.shape, a.tobytes()))

    def i8(self, name, w8, scale, zero):
        assert w8.dtype == np.int8 and w8.ndim == 2
        o = w8.shape[0]
        assert scale.shape == (o,) and zero.shape == (o,)
        data = w8.tobytes() + scale.astype(np.float32).tobytes() + zero.astype(np.float32).tobytes()
        self.items.append((name, I8, w8.shape, data))

    def save(self, path):
        head = 16 + 96 * len(self.items)
        offset = (head + 63) // 64 * 64
        entries, blobs = [], []
        for name, dtype, shape, data in self.items:
            assert len(name) < 64, name
            shape = list(shape) + [1] * (2 - len(shape)) if len(shape) <= 2 else None
            assert shape is not None, name
            entries.append(
                name.encode().ljust(64, b"\0")
                + struct.pack("<IIIIQQ", dtype, 2, shape[0], shape[1], offset, len(data))
            )
            blobs.append((offset, data))
            offset = (offset + len(data) + 63) // 64 * 64
        with open(path + ".tmp", "wb") as f:
            f.write(b"GAMC" + struct.pack("<III", 1, len(self.items), 0))
            for e in entries:
                f.write(e)
            for off, data in blobs:
                f.seek(off)
                f.write(data)
            f.truncate(offset)
        os.replace(path + ".tmp", path)


def export_encoder(gr, w):
    lin, _ = quantized_linears(gr)
    init = gr.init
    P = "encoder.encoder."

    # Фронтенд.
    for key in ("conv1", "conv2", "out"):
        q = lin.pop("encoder.encoder_embed." + key)
        w.i8(f"fe.{key}", q[0], q[1], q[2])
        w.f32(f"fe.{key}.b", q[3])
    w.f32("fe.conv3", init["encoder.encoder_embed.conv3.weight"].reshape(64, -1))
    w.f32("fe.conv3.b", init["encoder.encoder_embed.conv3.bias"])
    # ConvNeXt: depthwise 3x3 хранится развёрнутым в view_6 [1, C, 9, 1].
    dw = [n for n in gr.g.node if n.op_type == "Mul" and any(
        i in init and init[i].shape[1:] == (64, 9, 1) for i in n.input)][0]
    dw_w = [init[i] for i in dw.input if i in init][0].reshape(64, 9)
    add = gr.users(gr.users(dw.output[0], "ReduceSum")[0].output[0], "Add")[0]
    dw_b = [init[i] for i in add.input if i in init][0].reshape(64)
    w.f32("fe.dw", dw_w)
    w.f32("fe.dw.b", dw_b)
    for k in ("pointwise_conv1", "pointwise_conv2"):
        t = init[f"encoder.encoder_embed.convnext.{k}.weight"]
        w.f32(f"fe.{k}", t.reshape(t.shape[0], t.shape[1]))
        w.f32(f"fe.{k}.b", init[f"encoder.encoder_embed.convnext.{k}.bias"])

    # Паддинги фронтенда: ожидаем причинную схему (1, 1, 2, 0) у conv1 и ConvNeXt.
    pads = sorted({tuple(init[n.input[1]].tolist()) for n in gr.g.node
                   if n.op_type == "Pad" and n.input[1] in init})
    print("паддинги фронтенда:", pads)

    # Стеки.
    stacks = sorted({int(n.split(".")[3]) for n in init if n.startswith(P + "encoders.")})
    cfg = []
    for s in stacks:
        pw = P + f"encoders.{s}.proj.weight"
        # mul_N = weight * scale (константа OrthogonalLinear).
        mul = gr.users(pw, "Mul")[0]
        ps = gr.scalar_of(mul)
        proj = init[pw] * ps
        w.f32(f"s{s}.proj", proj)  # [out][in]
        # Прямая проекция: MatMul(x, Transpose(mul)) -> linear; на ней Mul(rs0) и Mul(input_scale).
        tr = gr.users(mul.output[0], "Transpose")[0]
        mm = gr.users(tr.output[0], "MatMul")[0]
        rs0, inscale = None, None
        for u in gr.users(mm.output[0], "Mul"):
            named = [i for i in u.input if i in init and "input_scale" in i]
            if named:
                inscale = float(init[named[0]].reshape(-1)[0])
            else:
                rs0 = gr.scalar_of(u)
        layers = sorted({int(n.split(".")[5]) for n in init if n.startswith(P + f"encoders.{s}.layers.")})
        rs = [rs0]
        for l in layers:
            nw = P + f"encoders.{s}.layers.{l}.norm.weight"
            out = gr.users(nw, "Mul")[0].output[0]
            scales = [gr.scalar_of(u) for u in gr.users(out, "Mul") if gr.scalar_of(u) is not None]
            rs.append(scales[0] if scales else 1.0)
        w.f32(f"s{s}.rs", rs)
        w.f32(f"s{s}.input_scale", [inscale])
        dim = proj.shape[0]
        conv = False
        for l in layers:
            L = P + f"encoders.{s}.layers.{l}."
            p = f"s{s}.l{l}."
            for mod in ("feed_forward1.in_proj", "feed_forward1.out_proj", "self_attn.qk_in_proj",
                        "self_attn.vg_in_proj", "self_attn.out_proj", "conv_module.in_proj",
                        "conv_module.out_proj", "feed_forward2.in_proj", "feed_forward2.out_proj"):
                if L + mod not in lin:
                    continue
                q = lin.pop(L + mod)
                short = mod.replace("feed_forward", "ff").replace("self_attn.", "").replace("conv_module.", "cv_")
                w.i8(p + short, q[0], q[1], q[2])
                w.f32(p + short + ".b", q[3])
            w.f32(p + "in_norm", init[L + "self_attn.in_norm.weight"])
            w.f32(p + "norm", init[L + "norm.weight"])
            if L + "conv_module.depthwise_conv.weight" in init:
                conv = True
                k = init[L + "conv_module.depthwise_conv.weight"]
                w.f32(p + "cv_dw", k.reshape(k.shape[0], k.shape[2]))
                w.f32(p + "cv_dw.b", init[L + "conv_module.depthwise_conv.bias"])
                w.f32(p + "cv_mean", init[L + "conv_module.weighted_mean.weights"])
        qk = init[P + f"encoders.{s}.layers.0.self_attn.qk_in_proj.bias"].shape[0]
        vg = init[P + f"encoders.{s}.layers.0.self_attn.vg_in_proj.bias"].shape[0]
        ds = proj.shape[1] // 768
        cfg.append((ds, dim, len(layers), qk // 2 // 32, vg // 3 // 32, int(conv)))
        print(f"стек {s}: ds={ds} dim={dim} слоёв={len(layers)} голов={qk // 64} "
              f"свёртка={conv} input_scale={inscale:.6f} rs={np.round(rs, 5).tolist()}")
    assert not lin, f"не разобраны: {list(lin)}"
    w.f32("cfg", np.array(cfg, dtype=np.float32))
    w.f32("out_norm.scale", [float(init[P + "out_norm.scale"])])
    # Масштаб внимания: Mul(q, c) и Mul(k, c), c = qdim^-0.25.
    qs = [gr.scalar_of(n) for n in gr.g.node if n.op_type == "Mul" and n.name == "node_Mul_581"]
    print("масштаб q и k:", qs, "ожидается", 32 ** -0.25)
    # RMSNorm eps и коэффициент 0.25 — для проверки.
    print("eps:", init.get("val_453"), "доля слоя:", init.get("val_631"))


def export_heads(dec, joint, w):
    init = dec.init
    w.f32("dec.embed", init["embed.weight"])
    lstm = [n for n in dec.g.node if n.op_type == "DynamicQuantizeLSTM"][0]
    W = init[lstm.input[1]][0].astype(np.float32) * init[lstm.input[8]].reshape(1, -1)
    R = init[lstm.input[2]][0].astype(np.float32) * init[lstm.input[10]].reshape(1, -1)
    assert not init[lstm.input[9]].any() and not init[lstm.input[11]].any(), "ненулевая точка LSTM"
    b = init[lstm.input[3]].reshape(2, -1)
    w.f32("dec.W", W.T)  # [4H][in], порядок гейтов ONNX: i, o, f, c
    w.f32("dec.R", R.T)
    w.f32("dec.b", b[0] + b[1])
    lin, _ = quantized_linears(joint)
    for key, name in (("enc", "joint.enc"), ("pred", "joint.pred"), ("joint_net.1", "joint.out")):
        q = lin.pop(key)
        w.i8(name, q[0], q[1], q[2])
        w.f32(name + ".b", q[3])


def export_frontend(pre, w):
    init = pre.init
    w.f32("mel.window", init["hann_window_v3_0_cast"])
    w.f32("mel.fbanks", init["melscale_fbanks_v3_2_cast"].T)  # [64][161]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    d, out = sys.argv[1], sys.argv[2]
    here = os.path.dirname(os.path.abspath(__file__))
    w = Writer()
    export_frontend(Graph(os.path.join(here, "..", "assets", "gigaam_v3.onnx")), w)
    export_encoder(Graph(os.path.join(d, "v4_rnnt_encoder.int8.onnx")), w)
    export_heads(Graph(os.path.join(d, "v4_rnnt_e2e_decoder.int8.onnx")),
                 Graph(os.path.join(d, "v4_rnnt_e2e_joint.int8.onnx")), w)
    w.save(out)
    print(f"записано {out}: {len(w.items)} тензоров, {os.path.getsize(out) / 1e6:.1f} МБ")


if __name__ == "__main__":
    main()
