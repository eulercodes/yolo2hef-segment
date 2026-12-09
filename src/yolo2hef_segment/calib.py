import random
from pathlib import Path

import cv2
import numpy as np
import yaml

from .common import letterbox
from .util import jdump, log

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _images(entry):
    items = entry if isinstance(entry, (list, tuple)) else [entry]
    out = []
    for e in items:
        p = Path(e)
        if p.is_dir():
            out += [str(f) for f in sorted(p.rglob("*")) if f.suffix.lower() in EXT]
        elif p.suffix == ".txt":
            out += [l.strip() for l in p.read_text().splitlines() if l.strip()]
        elif p.suffix.lower() in EXT:
            out.append(str(p))
    return out


def _label_path(img):
    s = img.replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")
    return str(Path(s).with_suffix(".txt"))


def dataset(data_yaml):
    p = Path(data_yaml).resolve()
    d = yaml.safe_load(p.read_text())
    root = Path(d.get("path") or p.parent)
    if not root.is_absolute():
        root = (p.parent / root).resolve()

    def res(e):
        items = e if isinstance(e, (list, tuple)) else [e]
        return [str(x if Path(x).is_absolute() else root / x) for x in items]
    return dict(train=res(d["train"]), val=res(d.get("val") or d["train"]), names=d.get("names"))


def run(cfg, w):
    d = dataset(cfg["data"])
    train, val = _images(d["train"]), _images(d["val"])
    if not train:
        raise FileNotFoundError(f"no images found for train: {d['train']}")
    rnd = random.Random(cfg["quant"]["calib_seed"])
    pool = train + val if len(train) < cfg["quant"]["calib_images"] else train
    rnd.shuffle(pool)
    n = min(cfg["quant"]["calib_images"], len(pool))
    if n < 300:
        log(f"warning: only {n} calibration images; Hailo recommends >=1024 in-domain")
    sz = cfg["imgsz"]
    arr = np.lib.format.open_memmap(str(w.p("calib.npy")), mode="w+", dtype=np.uint8, shape=(n, sz, sz, 3))
    k = 0
    for f in pool:
        im = cv2.imread(f)
        if im is None:
            continue
        arr[k] = cv2.cvtColor(letterbox(im, sz)[0], cv2.COLOR_BGR2RGB)
        k += 1
        if k == n:
            break
    arr.flush()
    if k < n:
        a = np.load(w.p("calib.npy"), mmap_mode="r")[:k]
        np.save(w.p("calib.npy"), np.ascontiguousarray(a))
    vs = val[:]
    rnd.shuffle(vs)
    vs = vs[:cfg["eval"]["images"]]
    samples = []
    for f in vs:
        lp = _label_path(f)
        rows = []
        if Path(lp).exists():
            rows = [[float(x) for x in l.split()] for l in Path(lp).read_text().splitlines() if l.strip()]
        samples.append(dict(image=f, labels=rows))
    jdump(dict(task=cfg["task"], samples=samples), w.p("valset.json"))
    log(f"calib set {k} images, eval set {len(samples)} images")
