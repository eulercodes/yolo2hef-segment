import io
import json
import tarfile

import cv2
import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

REG = 16


def make_onnx(task, sz=640, nc=3, nm=32, bad=False):
    nodes, inits = [], []

    def conv(name, x, cout):
        inits.append(nh.from_array(np.zeros((cout, 8, 1, 1), np.float32), name + "_w"))
        nodes.append(h.make_node("Conv", [x, name + "_w"], [name + "_o"], name=name))
    nodes.append(h.make_node("Conv", ["images", "bb_w"], ["f0" if bad else "f"], name="/model.0/conv/Conv"))
    if bad:
        nodes.append(h.make_node("NonZero", ["f0"], ["f"], name="post_nz"))
    inits.append(nh.from_array(np.zeros((8, 3, 1, 1), np.float32), "bb_w"))
    for i in range(3):
        conv(f"/model.22/cv2.{i}/cv2.{i}.2/Conv", "f", 4 * REG)
        conv(f"/model.22/cv3.{i}/cv3.{i}.2/Conv", "f", nc)
        if task == "segment":
            conv(f"/model.22/cv4.{i}/cv4.{i}.2/Conv", "f", nm)
    conv("/model.22/proto/cv3/conv/Conv", "f", nm)
    nodes.append(h.make_node("Sigmoid", ["/model.22/proto/cv3/conv/Conv_o"], ["sg"], name="/model.22/proto/cv3/act/Sigmoid"))
    nodes.append(h.make_node("Mul", ["/model.22/proto/cv3/conv/Conv_o", "sg"], ["proto_out"], name="/model.22/proto/cv3/act/Mul"))
    nodes.append(h.make_node("TopK", ["/model.22/cv3.0/cv3.0.2/Conv_o", "k"], ["tv", "ti"], name="post_topk"))
    inits.append(nh.from_array(np.array([5], np.int64), "k"))
    nodes.append(h.make_node("Identity", ["tv"], ["output0"], name="id0"))
    outs = [h.make_tensor_value_info("output0", T.FLOAT, [1, 5, 80, 80]),
            h.make_tensor_value_info("proto_out", T.FLOAT, [1, nm, sz // 4, sz // 4])]
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("images", T.FLOAT, [1, 3, sz, sz])], outs, inits)
    return h.make_model(g, opset_imports=[h.make_opsetid("", 11)])


def fake_hn(info):
    layers, order = {}, []
    for k, n in enumerate(info["end_nodes"], 41):
        ln = f"net/conv{k}"
        layers[ln] = dict(original_names=[n], output_shapes=[[-1, 1, 1, 1]])
        order.append(ln)
    return dict(layers=layers, net_params=dict(output_layers_order=order))


def har_bytes(hn):
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w") as t:
        b = json.dumps(hn).encode()
        ti = tarfile.TarInfo("m.hn")
        ti.size = len(b)
        t.addfile(ti, io.BytesIO(b))
    return bio.getvalue()


def encode_raw(gt, sz, nc, nm, native, noise=0.0, rng=None, seg=False):
    strides = [8, 16, 32]
    lv = {s: dict(box=np.full((sz // s, sz // s, 4 * REG), 0.0, np.float32),
                  cls=np.full((sz // s, sz // s, nc), -10.0 if native else 0.0, np.float32),
                  coef=np.zeros((sz // s, sz // s, nm), np.float32)) for s in strides}
    for s in strides:
        lv[s]["box"][...] = -30.0
        lv[s]["box"][..., 0::REG] = 0.0
    proto = np.zeros((sz // 4, sz // 4, nm), np.float32)
    used = set()
    for j, (b, c) in enumerate(zip(gt["boxes"], gt["cls"])):
        x1, y1, x2, y2 = [float(v) for v in b]
        for s in strides:
            gx, gy = int(((x1 + x2) / 2) // s), int(((y1 + y2) / 2) // s)
            acx, acy = (gx + 0.5) * s, (gy + 0.5) * s
            d = [(acx - x1) / s, (acy - y1) / s, (x2 - acx) / s, (y2 - acy) / s]
            if min(d) >= 0 and max(d) <= REG - 1.5 and (s, gy, gx) not in used and gy < sz // s and gx < sz // s:
                break
        else:
            continue
        used.add((s, gy, gx))
        for k, dk in enumerate(d):
            lo = int(np.floor(dk))
            fr = dk - lo
            row = np.full(REG, -30.0, np.float32)
            row[lo] = np.log(max(1 - fr, 1e-6))
            row[lo + 1] = np.log(max(fr, 1e-6))
            if noise:
                row += rng.normal(0, noise, REG).astype(np.float32)
            lv[s]["box"][gy, gx, k * REG:(k + 1) * REG] = row
        lv[s]["cls"][gy, gx, int(c)] = 8.0 if native else (0.97 if not noise else 0.6)
        if seg and j < nm:
            lv[s]["coef"][gy, gx, j] = 4.0
            m = cv2.resize(gt["masks"][j].astype(np.float32), (sz // 4, sz // 4), interpolation=cv2.INTER_AREA)
            proto[:, :, j] = 2 * m - 1
    out = []
    for s in strides:
        out += [lv[s]["box"], lv[s]["cls"]] + ([lv[s]["coef"]] if seg else [])
    if seg:
        out.append(proto)
    return out


def encode_packed(gt, sz, nc, jitter=0.0, rng=None):
    per = [[] for _ in range(nc)]
    for b, c in zip(gt["boxes"], gt["cls"]):
        x1, y1, x2, y2 = (np.asarray(b) / sz).tolist()
        if jitter:
            x1, y1, x2, y2 = (np.array([x1, y1, x2, y2]) + rng.normal(0, jitter, 4)).tolist()
        per[int(c)].append([y1, x1, y2, x2, 0.9])
    arr = np.empty(nc, dtype=object)
    for c in range(nc):
        arr[c] = np.asarray(per[c], np.float32).reshape(-1, 5)
    return arr
