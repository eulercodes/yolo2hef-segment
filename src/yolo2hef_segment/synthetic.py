from pathlib import Path

import cv2
import numpy as np

NAMES = {0: "circle", 1: "square", 2: "triangle"}


def _shape(rng, cls, cx, cy, r):
    if cls == 0:
        a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)
    k, rot = (4, np.pi / 4) if cls == 1 else (3, -np.pi / 2)
    rot += rng.uniform(-0.4, 0.4)
    a = rot + np.arange(k) * 2 * np.pi / k
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def _sample(rng, w, h, n_obj):
    img = np.empty((h, w, 3), np.uint8)
    g = np.linspace(40, 110, w, dtype=np.float32)[None, :, None]
    img[:] = np.clip(g + rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)
    objs, boxes = [], []
    for _ in range(n_obj * 8):
        if len(objs) == n_obj:
            break
        r = rng.uniform(0.07, 0.17) * min(w, h)
        cx, cy = rng.uniform(r + 2, w - r - 2), rng.uniform(r + 2, h - r - 2)
        if any(np.hypot(cx - bx, cy - by) < r + br + 4 for bx, by, br in boxes):
            continue
        cls = int(rng.integers(0, 3))
        poly = _shape(rng, cls, cx, cy, r)
        col = [(220, 80, 60), (70, 200, 90), (60, 160, 240)][cls]
        cv2.fillPoly(img, [np.round(poly).astype(np.int32)], tuple(int(c + rng.integers(-20, 20)) for c in col))
        objs.append((cls, np.clip(poly, 0, [w - 1, h - 1])))
        boxes.append((cx, cy, r))
    return img, objs


def make(out, n_train=24, n_val=8, size=(640, 480), task="detect", seed=0):
    out, (w, h) = Path(out).resolve(), size
    rng = np.random.default_rng(seed)
    for split, n in (("train", n_train), ("val", n_val)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, objs = _sample(rng, w, h, int(rng.integers(1, 5)))
            cv2.imwrite(str(out / "images" / split / f"{i:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows = []
            for cls, poly in objs:
                if task == "segment":
                    rows.append(f"{cls} " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in poly))
                else:
                    x1, y1 = poly.min(0)
                    x2, y2 = poly.max(0)
                    rows.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            (out / "labels" / split / f"{i:04d}.txt").write_text("\n".join(rows) + "\n")
    names = "\n".join(f"  {k}: {v}" for k, v in NAMES.items())
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    return out / "data.yaml"
