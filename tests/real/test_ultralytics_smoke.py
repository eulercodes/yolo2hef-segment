from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("ultralytics")
ort = pytest.importorskip("onnxruntime")

from yolo2hef_segment import cli, config, synthetic, util  # noqa: E402

CFG = Path(__file__).resolve().parents[2] / "config.yaml"
CASES = [("detect", "yolov8n.yaml", 6), ("segment", "yolov8n-seg.yaml", 10),
         ("detect", "yolo11n.yaml", 6), ("segment", "yolo11n-seg.yaml", 10)]


def _cfg(tmp, task, model, **extra):
    data = synthetic.make(tmp / "ds", 16, 8, (320, 240), task, seed=1)
    ov = dict(task=task, model=model, data=str(data), imgsz=160, workdir=str(tmp / "w"),
              train=dict(epochs=1, batch=4, workers=0, device="cpu", patience=5, extra=dict(plots=False)))
    ov.update(extra)
    cfg = config.load(CFG, ov)
    return cfg, util.W(cfg)


@pytest.mark.ultralytics
@pytest.mark.parametrize("task,model,n_end", CASES)
def test_train_export_endnodes(tmp_path, task, model, n_end):
    cfg, w = _cfg(tmp_path, task, model)
    for s in ("train", "eval_pt", "onnx", "calib"):
        cli.run_stage(s, cfg, w)
    info = util.jload(w.p("endnodes.json"))
    assert info["nc"] == 3 and info["reg_max"] == 16 and info["opset"] == 11
    assert len(info["end_nodes"]) == n_end and info["names"]["0"] == "circle"
    if task == "segment":
        assert info["nm"] == 32 and info["proto"]
    sess = ort.InferenceSession(str(w.p("model.onnx")), providers=["CPUExecutionProvider"])
    out = sess.run(None, {info["input_name"]: np.zeros((1, 3, 160, 160), np.float32)})
    assert out[0].shape[1] == 4 + 3 + (32 if task == "segment" else 0)
    assert w.p("calib.npy").exists() and util.jload(w.p("valset.json"))["samples"]


@pytest.mark.ultralytics
@pytest.mark.prune
@pytest.mark.parametrize("task,model", [("detect", "yolov8n.yaml"), ("segment", "yolov8n-seg.yaml"),
                                         ("detect", "yolo11n.yaml"), ("segment", "yolo11n-seg.yaml")])
def test_prune_keeps_head_contract(tmp_path, task, model):
    cfg, w = _cfg(tmp_path, task, model, prune=dict(enabled=True, ratio=0.2, finetune_epochs=1, round_to=8))
    for s in ("train", "prune", "onnx"):
        cli.run_stage(s, cfg, w)
    st = util.jload(w.p("prune_stats.json"))
    assert st["macs_after"] < st["macs_before"]
    info = util.jload(w.p("endnodes.json"))
    assert info["nc"] == 3 and info["reg_max"] == 16 and (task == "detect" or info["nm"] == 32)
