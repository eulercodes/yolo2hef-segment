import shutil
from pathlib import Path

from .util import jdump, log


def train(cfg, w):
    from ultralytics import YOLO
    t = cfg["train"]
    m = YOLO(cfg["model"])
    m.train(data=cfg["data"], imgsz=cfg["imgsz"], epochs=t["epochs"], batch=t["batch"], device=t["device"],
            workers=t["workers"], patience=t["patience"], project=str(w.p()), name="train", exist_ok=True, **t["extra"])
    best = Path(m.trainer.best)
    dst = w.p("float.pt")
    shutil.copy(best, dst)
    log(f"float checkpoint -> {dst}")
    return dst


def eval_pt(cfg, w, weights, tag):
    from ultralytics import YOLO
    r = YOLO(str(weights)).val(data=cfg["data"], imgsz=cfg["imgsz"], conf=cfg["eval"]["conf"], iou=cfg["eval"]["iou"],
                               batch=1, plots=False, project=str(w.p()), name=f"val_{tag}", exist_ok=True)
    out = dict(box_map50=float(r.box.map50), box_map=float(r.box.map))
    if cfg["task"] == "segment":
        out.update(mask_map50=float(r.seg.map50), mask_map=float(r.seg.map))
    jdump(out, w.p(f"metrics_{tag}.json"))
    log(f"{tag}: {out}")
    return out
