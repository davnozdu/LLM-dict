"""Gemm canonicalization from fast-dpdfnet (Apache-2.0); unused passes removed."""
import copy
import numpy as np

def _gemms_to_matmul_add(model):
    """Convert remaining Gemm(transB=1) nodes into MatMul + Add so ORT supports per-channel QInt8."""
    import onnx
    from onnx import helper, numpy_helper

    m = copy.deepcopy(model)
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    new_inits = list(m.graph.initializer)
    new_nodes = []
    mm_names: list[str] = []
    added_w: set[str] = set()

    for n in m.graph.node:
        if n.op_type == "Gemm" and len(n.input) >= 2 and n.input[1] in inits:
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            w = inits[n.input[1]]
            if attrs.get("transB", 0) == 1:
                w = w.T.copy()
            wt_name = n.input[1] + ".mm_T"
            if wt_name not in added_w:
                new_inits.append(numpy_helper.from_array(w.astype(np.float32), wt_name))
                added_w.add(wt_name)
            has_bias = len(n.input) > 2 and bool(n.input[2])
            mm_out = n.output[0] + "_mm_raw" if has_bias else n.output[0]
            mm_node_name = n.name + "_MatMul"
            mm_names.append(mm_node_name)
            new_nodes.append(helper.make_node("MatMul", [n.input[0], wt_name], [mm_out], name=mm_node_name))
            if has_bias:
                new_nodes.append(helper.make_node("Add", [mm_out, n.input[2]], [n.output[0]], name=n.name + "_Bias"))
        else:
            new_nodes.append(n)

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    return _prune_dead_nodes_and_initializers(m), mm_names

def _prune_dead_nodes_and_initializers(model):
    import onnx

    m = copy.deepcopy(model)
    changed = True
    while changed:
        changed = False
        used = {o.name for o in m.graph.output}
        for n in m.graph.node:
            for inp in n.input:
                if inp:
                    used.add(inp)
        kept = []
        for n in m.graph.node:
            if all(o not in used for o in n.output):
                changed = True
            else:
                kept.append(n)
        del m.graph.node[:]
        m.graph.node.extend(kept)

    used_inits = {inp for n in m.graph.node for inp in n.input if inp}
    kept_inits = [i for i in m.graph.initializer if i.name in used_inits]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept_inits)
    del m.graph.value_info[:]
    return m
