from pathlib import Path

import numpy as np
import onnx
import pytest
from helpers import fake_hn, make_onnx

from yolo2hef_segment import config, dfc, metrics, onnx_tools, post
from yolo2hef_segment.common import letterbox

SZ, NC, NM, REG = 640, 3, 32, 16
CFG = Path(__file__).resolve().parents[1] / "config.yaml"


@pytest.mark.parametrize("task,n_end", [("detect", 6), ("segment", 10)])
def test_endnode_discovery(tmp_path, task, n_end):
    p = tmp_path / "m.onnx"
    onnx.save(make_onnx(task), p)
    info = onnx_tools.analyze(p, task, SZ, {0: "a", 1: "b", 2: "c"})
    assert info["nc"] == NC and info["reg_max"] == REG and len(info["end_nodes"]) == n_end
    assert info["end_nodes"][0].endswith("cv2.0/cv2.0.2/Conv") and info["end_nodes"][1].endswith("cv3.0/cv3.0.2/Conv")
    if task == "segment":
        assert info["nm"] == NM and info["end_nodes"][-1] == "/model.22/proto/cv3/act/Mul"


def test_post_ops_inside_cut_graph_rejected(tmp_path):
    p = tmp_path / "bad.onnx"
    onnx.save(make_onnx("detect", bad=True), p)
    with pytest.raises(RuntimeError, match="NonZero"):
        onnx_tools.analyze(p, "detect", SZ)


def test_missing_head_nodes_message(tmp_path):
    m = make_onnx("detect")
    for n in m.graph.node:
        n.name = n.name.replace("cv3.1", "zz")
    p = tmp_path / "m.onnx"
    onnx.save(m, p)
    with pytest.raises(RuntimeError, match="Netron"):
        onnx_tools.analyze(p, "detect", SZ)


def test_layer_map_and_model_script(tmp_path):
    p = tmp_path / "m.onnx"
    onnx.save(make_onnx("detect"), p)
    info = onnx_tools.analyze(p, "detect", SZ, {0: "a", 1: "b", 2: "c"})
    L = dfc.map_layers(fake_hn(info), info)
    assert L["reg"][0] == "net/conv41" and L["cls"][0] == "net/conv42"
    cfg = config.load(CFG)
    cfg["nms"]["mode"] = "packed"
    js = dfc.nms_json(cfg, info, L, "json_short", "net")
    assert js["bbox_decoders"][0]["reg_layer"] == "conv41" and js["classes"] == NC and js["image_dims"] == [SZ, SZ]
    a = dfc.make_alls(cfg, L, "/x/nms.json", "json_short", 500)
    assert "change_output_activation(conv42, sigmoid)" in a and "nms_postprocess(" in a and "calibset_size=256" in a
    a2 = dfc.make_alls(cfg, L, "", "auto", 100)
    assert "nms_postprocess(meta_arch=yolov8, engine=cpu)" in a2 and "dataset_size=100" in a2


def test_shape_fallback_mapping(tmp_path):
    p = tmp_path / "m.onnx"
    onnx.save(make_onnx("detect"), p)
    info = onnx_tools.analyze(p, "detect", SZ)
    hn = fake_hn(info)
    shapes = {0: (80, 64), 1: (80, NC), 2: (40, 64), 3: (40, NC), 4: (20, 64), 5: (20, NC)}
    for i, ln in enumerate(hn["net_params"]["output_layers_order"]):
        hn["layers"][ln]["original_names"] = []
        hn["layers"][ln]["output_shapes"] = [[-1, shapes[i][0], shapes[i][0], shapes[i][1]]]
    L = dfc.map_layers(hn, info)
    assert L["reg"] == ["net/conv41", "net/conv43", "net/conv45"] and L["cls"][2] == "net/conv46"


def _outs(box, cls_id, seg):
    from helpers import encode_raw
    gt = dict(boxes=np.array([box], np.float32), cls=np.array([cls_id]), masks=np.zeros((1, SZ, SZ), bool))
    x1, y1, x2, y2 = map(int, box)
    gt["masks"][0, y1:y2, x1:x2] = True
    arrs = encode_raw(gt, SZ, NC, NM, native=True, seg=seg)
    names = ["box0", "cls0"] + (["coef0"] if seg else []) + ["box1", "cls1"] + (["coef1"] if seg else []) + ["box2", "cls2"] + (["coef2"] if seg else []) + (["proto"] if seg else [])
    return dict(zip(names, arrs))


@pytest.mark.parametrize("seg", [False, True])
def test_unpacked_decode(seg):
    box = (100.0, 150.0, 300.0, 350.0)
    outs = _outs(box, 1, seg)
    o = dict(box=["box0", "box1", "box2"], cls=["cls0", "cls1", "cls2"], coef=["coef0", "coef1", "coef2"] if seg else [], proto="proto" if seg else None)
    meta = dict(task="segment" if seg else "detect", imgsz=SZ, nc=NC, reg_max=REG, nm=NM if seg else None,
                strides=[8, 16, 32], nms_mode="unpacked", outputs=o)
    r = post.run_post_letterbox({k: v[None] for k, v in outs.items()}, meta, 0.25, 0.7, native=True)
    assert len(r["scores"]) == 1 and r["cls"][0] == 1
    assert np.allclose(r["boxes"][0], box, atol=2.5)
    if seg:
        ys, xs = np.nonzero(r["masks"][0])
        assert 94 <= xs.min() and xs.max() <= 306 and 144 <= ys.min() and r["masks"][0].sum() > 30000
    img = np.zeros((480, 640, 3), np.uint8)
    _, rr, pad = letterbox(img, SZ)
    r2 = post.run_post(outs, meta, rr, pad, img.shape[:2], 0.25, 0.7, native=True)
    assert len(r2["scores"]) == 1 and (not seg or r2["masks"][0].shape == (480, 640))
    meta2 = dict(meta, outputs=dict(box=["x"] * 3, cls=["y"] * 3, coef=["z"] * 3 if seg else [], proto="p" if seg else None))
    assert len(post.run_post_letterbox(outs, meta2, 0.25, 0.7, native=True)["scores"]) == 1


def test_packed_parse():
    flat = np.concatenate([[0], [2], [0.1, 0.2, 0.3, 0.4, 0.9, 0.5, 0.6, 0.7, 0.8, 0.8], [0]]).astype(np.float32)
    d = post.parse_nms_by_class(flat, 3)
    assert d.shape == (2, 6) and d[0, 5] == 1 and np.allclose(d[0, :4], [0.2, 0.1, 0.4, 0.3])
    assert post.parse_nms_by_class([np.zeros((0, 5)), np.array([[0.1, 0.2, 0.3, 0.4, 0.9]]), np.zeros((0, 5))], 3).shape == (1, 6)
    with pytest.raises(ValueError):
        post.parse_nms_by_class(np.array([5.0, 1, 2], np.float32), 1)


def test_metrics_perfect_and_miss():
    gt = dict(cls=np.array([0, 1]), boxes=np.array([[10, 10, 50, 50], [60, 60, 120, 140]], np.float32))
    ev = metrics.Evaluator()
    ev.add(dict(boxes=gt["boxes"].copy(), scores=np.array([.9, .8]), cls=gt["cls"].copy()), gt)
    assert ev.result()["box_map"] > 0.99
    ev = metrics.Evaluator()
    ev.add(dict(boxes=np.array([[200, 200, 240, 240]], np.float32), scores=np.array([.9]), cls=np.array([0])), gt)
    assert ev.result()["box_map50"] == 0.0
    ev = metrics.Evaluator(seg=True)
    g = metrics.load_gt([[0, 0.1, 0.1, 0.4, 0.1, 0.4, 0.4, 0.1, 0.4]], (480, 640), 1.0, (0, 80), SZ, True)
    ev.add(dict(boxes=g["boxes"].copy(), scores=np.array([.9]), cls=np.array([0]), masks=g["masks"].copy()), g)
    r = ev.result()
    assert r["mask_map50"] > 0.99 and r["box_map50"] > 0.99


def test_config_rules():
    assert config.load(CFG, dict(task="segment"))["nms"]["mode"] == "unpacked"
    with pytest.raises(ValueError):
        config.load(CFG, dict(device="hailo9"))
    with pytest.raises(ValueError):
        config.load(CFG, dict(model="yolo26n.pt"))
    with pytest.raises(ValueError):
        config.load(CFG, dict(imgsz=650))


def test_device_dfc_mismatch(monkeypatch):
    from yolo2hef_segment import devices
    monkeypatch.setattr(devices, "dfc_version", lambda: "5.5.0")
    with pytest.raises(RuntimeError, match="3.x"):
        devices.check_dfc("hailo8l")
    assert devices.check_dfc("hailo10h") == "5.5.0"
