import contextlib
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest
from helpers import encode_packed, encode_raw, fake_hn, har_bytes, make_onnx

from yolo2hef_segment import cli, config, devices, dfc, metrics, onnx_tools, synthetic, util
from yolo2hef_segment.common import letterbox

SZ = 160
STATE = {}


class StubRunner:
    def __init__(self, hw_arch=None, har=None):
        self.har = str(har) if har else None
        self.i = 0

    def translate_onnx_model(self, path, name, start_node_names=None, end_node_names=None, net_input_shapes=None):
        assert net_input_shapes == {start_node_names[0]: [1, 3, SZ, SZ]}
        STATE["hn"] = fake_hn(onnx_tools.analyze(path, STATE["task"], SZ))
        STATE["end_nodes"] = list(end_node_names)

    def save_har(self, p):
        Path(p).write_bytes(har_bytes(STATE["hn"]))

    def load_model_script(self, s):
        STATE["alls"] = s

    def optimize(self, data):
        assert data.dtype == np.float32 and data.shape[1:] == (SZ, SZ, 3) and data.max() > 1.5
        STATE["optimized"] = True

    def compile(self):
        return b"HEF"

    @contextlib.contextmanager
    def infer_context(self, ctx):
        yield ctx

    def infer(self, ctx, x):
        native = ctx == "native"
        if native:
            assert x.max() <= 1.0
        else:
            assert x.max() > 1.5
        seg = STATE["task"] == "segment"
        vs = json.loads(Path(STATE["w"].p("valset.json")).read_text())["samples"]
        rng = np.random.default_rng(self.i)
        per = []
        for _ in range(len(x)):
            s = vs[self.i]
            self.i += 1
            im = cv2.imread(s["image"])
            _, r, pad = letterbox(im, SZ)
            gt = metrics.load_gt(s["labels"], im.shape, r, pad, SZ, seg)
            if STATE["packed"] and not native:
                per.append(encode_packed(gt, SZ, 3, jitter=0.002 if STATE["noise"] else 0.0, rng=rng))
            else:
                per.append(encode_raw(gt, SZ, 3, 32, native, noise=0.0 if native else STATE["noise"], rng=rng, seg=seg))
        if STATE["packed"] and not native:
            return per
        return [np.stack([p[k] for p in per]) for k in range(len(per[0]))]


@pytest.fixture
def stub(monkeypatch, tmp_path):
    mod = types.ModuleType("hailo_sdk_client")
    mod.ClientRunner = StubRunner
    mod.InferenceContext = types.SimpleNamespace(SDK_NATIVE="native", SDK_QUANTIZED="quant")
    monkeypatch.setitem(sys.modules, "hailo_sdk_client", mod)
    monkeypatch.setattr(devices, "dfc_version", lambda: "3.34.0")
    monkeypatch.setattr(dfc, "check_dfc", lambda d: "3.34.0")
    STATE.clear()
    return tmp_path


def _setup(tmp, task, nms, noise):
    data = synthetic.make(tmp / "ds", 12, 8, (320, 240), task, seed=3)
    cfg = config.load(Path(__file__).resolve().parents[1] / "config.yaml",
                      dict(task=task, data=str(data), imgsz=SZ, workdir=str(tmp / "w"), nms=dict(mode=nms),
                           quant=dict(calibset_size=8, finetune_dataset_size=8), eval=dict(images=8)))
    w = util.W(cfg)
    onnx.save(make_onnx(task, SZ), w.p("model.onnx"))
    info = onnx_tools.analyze(w.p("model.onnx"), task, SZ, synthetic.NAMES)
    util.jdump(info, w.p("endnodes.json"))
    STATE.update(task=task, w=w, packed=cfg["nms"]["mode"] == "packed", noise=noise)
    return cfg, w


def _run(cfg, w):
    for s in ("calib", "parse", "optimize", "eval", "compile", "bundle"):
        cli.run_stage(s, cfg, w)
    return util.jload(w.p("eval_report.json"))


@pytest.mark.parametrize("task,nms", [("detect", "unpacked"), ("detect", "packed"), ("segment", "unpacked")])
def test_pipeline_mock(stub, task, nms):
    cfg, w = _setup(stub, task, nms, noise=0.6)
    rep = _run(cfg, w)
    nat, q = rep["native_float"], rep["quantized"]
    assert nat["box_map50"] > 0.95 and nat["box_map"] > 0.8, rep
    assert 0.5 < q["box_map50"] <= 1.0, rep
    assert "retention" in rep
    if task == "segment":
        assert nat["mask_map50"] > 0.8 and q["mask_map50"] > 0.3, rep
    assert w.p(f"{cfg['name']}.hef").read_bytes() == b"HEF"
    alls = w.p("model.alls").read_text()
    assert ("nms_postprocess" in alls) == (nms == "packed") and "change_output_activation" in alls
    assert (w.p("nms.json").exists()) == (nms == "packed")
    meta = util.jload(w.p("deploy/meta.json"))
    assert meta["nms_mode"] == nms and meta["nc"] == 3 and meta["names"] == ["circle", "square", "triangle"]
    for f in ("infer_hailo.py", "post.py", "common.py", "setup_pi.sh", "check_on_device.sh", f"{cfg['name']}.hef"):
        assert w.p("deploy", f).exists(), f


def test_nms_retry_ladder(stub, monkeypatch):
    cfg, w = _setup(stub, "detect", "packed", 0.0)
    for s in ("calib", "parse"):
        cli.run_stage(s, cfg, w)
    seen = []
    orig = StubRunner.optimize

    def flaky(self, data):
        seen.append(STATE["alls"])
        if len(seen) < 3:
            raise RuntimeError("NMSConfigPostprocessException: layer doesn't have one output layer")
        orig(self, data)
    monkeypatch.setattr(StubRunner, "optimize", flaky)
    cli.run_stage("optimize", cfg, w)
    assert w.p("nms_variant.txt").read_text() == "auto" and "nms_postprocess(meta_arch=yolov8, engine=cpu)" in seen[-1]
    assert f"{cfg['name']}/conv41" in w.p("nms.json").read_text()


def test_non_nms_errors_not_retried(stub, monkeypatch):
    cfg, w = _setup(stub, "detect", "packed", 0.0)
    for s in ("calib", "parse"):
        cli.run_stage(s, cfg, w)
    monkeypatch.setattr(StubRunner, "optimize", lambda self, d: (_ for _ in ()).throw(MemoryError("oom")))
    with pytest.raises(MemoryError):
        cli.run_stage("optimize", cfg, w)


def test_calib_properties(stub):
    cfg, w = _setup(stub, "detect", "packed", 0.0)
    cli.run_stage("calib", cfg, w)
    a = np.load(w.p("calib.npy"))
    assert a.dtype == np.uint8 and a.shape[1:] == (SZ, SZ, 3) and len(a) == 20
    vs = util.jload(w.p("valset.json"))
    assert len(vs["samples"]) == 8 and all(s["labels"] for s in vs["samples"])
