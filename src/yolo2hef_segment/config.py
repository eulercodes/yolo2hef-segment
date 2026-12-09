import copy
import re
from pathlib import Path

import yaml

from .devices import DEVICES

DEFAULTS = dict(
    task="detect",
    device="hailo8l",
    name="yolo_custom",
    model="yolov8n.pt",
    data="data.yaml",
    imgsz=640,
    workdir="runs/exp",
    allow_unverified_family=False,
    train=dict(epochs=100, batch=16, device=None, workers=8, patience=30, extra={}),
    prune=dict(enabled=False, ratio=0.3, round_to=8, finetune_epochs=30, finetune_lr=0.0005, on_failure="abort"),
    onnx=dict(opset=11, simplify=True),
    nms=dict(mode="packed", score_th=0.25, iou_th=0.7, max_per_class=100),
    quant=dict(calib_images=1024, calib_seed=0, calibset_size=256, finetune_dataset_size=1024,
               optimization_level=2, compression_level=0, finetune_epochs=4, finetune_lr=1e-4,
               output_a16=False, compiler_optimization_max=False, batch_size=8, extra_alls=[]),
    eval=dict(images=500, native=True, conf=0.001, iou=0.7),
)

FAMILY = re.compile(r"(yolov8|yolo11)", re.I)


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path, overrides=None):
    cfg = _merge(DEFAULTS, yaml.safe_load(Path(path).read_text()))
    cfg = _merge(cfg, overrides or {})
    validate(cfg)
    return cfg


def validate(cfg):
    if cfg["device"] not in DEVICES:
        raise ValueError(f"device must be one of {list(DEVICES)}")
    if cfg["task"] not in ("detect", "segment"):
        raise ValueError("task must be detect|segment")
    if not isinstance(cfg["imgsz"], int) or cfg["imgsz"] % 32:
        raise ValueError("imgsz must be a square int multiple of 32")
    if not FAMILY.search(Path(cfg["model"]).name) and not cfg["allow_unverified_family"]:
        raise ValueError("only yolov8/yolo11 heads are handled (see README: YOLO26 seg unsupported by Hailo export, "
                         "YOLO26 det head differs); set allow_unverified_family: true to bypass")
    if cfg["task"] == "segment" and cfg["nms"]["mode"] != "unpacked":
        cfg["nms"]["mode"] = "unpacked"
    if cfg["nms"]["mode"] not in ("packed", "unpacked"):
        raise ValueError("nms.mode must be packed|unpacked")
    if cfg["onnx"]["opset"] != 11:
        print("[yolo2hef] warning: Hailo flows use opset 11; other values are untested")
