import cv2
import numpy as np

try:
    from .common import boxes_to_orig
except ImportError:
    from common import boxes_to_orig


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def dfl(raw, reg_max):
    x = raw.reshape(-1, 4, reg_max)
    x = np.exp(x - x.max(-1, keepdims=True))
    x /= x.sum(-1, keepdims=True)
    return (x * np.arange(reg_max, dtype=np.float32)).sum(-1)


def nms(boxes, scores, thr):
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        r = order[1:]
        iw = np.maximum(0, np.minimum(x2[i], x2[r]) - np.maximum(x1[i], x1[r]))
        ih = np.maximum(0, np.minimum(y2[i], y2[r]) - np.maximum(y1[i], y1[r]))
        inter = iw * ih
        order = r[inter / (area[i] + area[r] - inter + 1e-9) <= thr]
    return np.asarray(keep, dtype=np.int64)


def decode_levels(levels, reg_max, apply_sigmoid):
    B, S, C = [], [], []
    for l in levels:
        H, W, _ = l["box"].shape
        d = dfl(l["box"].astype(np.float32).reshape(-1, 4 * reg_max), reg_max)
        gy, gx = np.mgrid[0:H, 0:W]
        cx, cy = gx.reshape(-1) + 0.5, gy.reshape(-1) + 0.5
        s = l["stride"]
        B.append(np.stack([(cx - d[:, 0]) * s, (cy - d[:, 1]) * s, (cx + d[:, 2]) * s, (cy + d[:, 3]) * s], 1))
        c = l["cls"].astype(np.float32).reshape(H * W, -1)
        S.append(sigmoid(c) if apply_sigmoid else c)
        if l.get("coef") is not None:
            C.append(l["coef"].astype(np.float32).reshape(H * W, -1))
    return np.concatenate(B), np.concatenate(S), (np.concatenate(C) if C else None)


def select(boxes, scores, coefs, conf, iou, max_det=300, pre_nms=3000):
    cls = scores.argmax(1)
    sc = scores[np.arange(len(scores)), cls]
    k = np.nonzero(sc > conf)[0]
    if len(k) > pre_nms:
        k = k[np.argsort(-sc[k])[:pre_nms]]
    if not len(k):
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64), None
    b, s, c = boxes[k], sc[k], cls[k]
    keep = nms(b + c[:, None].astype(np.float32) * 8192.0, s, iou)[:max_det]
    return b[keep], s[keep], c[keep], (coefs[k][keep] if coefs is not None else None)


def proto_masks(coefs, proto, boxes_in, imgsz, r=None, pad=None, shape=None):
    n = len(coefs)
    Hp, Wp, nm = proto.shape
    logits = (coefs @ proto.astype(np.float32).reshape(-1, nm).T).reshape(n, Hp, Wp)
    cols, rows = np.arange(Wp)[None, :], np.arange(Hp)[:, None]
    sx, sy = Wp / imgsz, Hp / imgsz
    out = []
    for i in range(n):
        x1, y1, x2, y2 = boxes_in[i]
        m = (cols >= x1 * sx) & (cols < x2 * sx) & (rows >= y1 * sy) & (rows < y2 * sy)
        up = cv2.resize(logits[i] * m, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
        if shape is not None:
            l, t = int(round(pad[0] - 0.1)), int(round(pad[1] - 0.1))
            nh, nw = int(round(shape[0] * r)), int(round(shape[1] * r))
            up = cv2.resize(up[t:t + nh, l:l + nw], (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        out.append(up > 0)
    return np.stack(out) if out else np.zeros((0,) + ((shape[:2]) if shape is not None else (imgsz, imgsz)), bool)


def parse_nms_by_class(buf, nc):
    if isinstance(buf, np.ndarray) and buf.dtype == object:
        buf = list(buf)
    rows = []
    if isinstance(buf, (list, tuple)):
        for c, a in enumerate(buf):
            a = np.asarray(a, np.float32).reshape(-1, 5)
            rows.append(np.c_[a, np.full(len(a), c, np.float32)])
    else:
        a = np.asarray(buf, np.float32).reshape(-1)
        off = 0
        for c in range(nc):
            n = int(a[off])
            off += 1
            if n < 0 or off + 5 * n > len(a):
                raise ValueError(f"bad NMS buffer at class {c}: count={n}, len={len(a)}")
            rows.append(np.c_[a[off:off + 5 * n].reshape(n, 5), np.full(n, c, np.float32)])
            off += 5 * n
    d = np.concatenate(rows) if rows else np.zeros((0, 6), np.float32)
    return d[:, [1, 0, 3, 2, 4, 5]]


def resolve(outs, meta):
    s, nc, reg, nm, sz = meta["strides"], meta["nc"], 4 * meta["reg_max"], meta.get("nm"), meta["imgsz"]
    o = meta["outputs"]
    res = {}
    arrs = {k: np.squeeze(v, 0) if v.ndim == 4 else v for k, v in outs.items()}

    def by_shape(h, c):
        hit = [k for k, v in arrs.items() if v.shape[0] == h and v.shape[-1] == c]
        return hit[0] if len(hit) == 1 else None
    for role, ch in (("box", reg), ("cls", nc), ("coef", nm)):
        if not o.get(role):
            continue
        res[role] = []
        for i, st in enumerate(s):
            n = o[role][i]
            if n not in arrs:
                n = by_shape(sz // st, ch)
            if n is None:
                raise KeyError(f"output for {role}[{i}] not found among {list(arrs)}")
            res[role].append(arrs[n])
    if o.get("proto"):
        n = o["proto"] if o["proto"] in arrs else by_shape(sz // 4, nm)
        if n is None:
            raise KeyError("proto output not found")
        res["proto"] = arrs[n]
    return res


def run_post(outs, meta, r, pad, shape, conf, iou, native=False, max_det=300, want_masks=True):
    sz = meta["imgsz"]
    if meta["nms_mode"] == "packed":
        d = parse_nms_by_class(outs["nms"] if "nms" in outs else next(iter(outs.values())), meta["nc"])
        d = d[d[:, 4] > conf]
        boxes = boxes_to_orig(d[:, :4] * sz, r, pad, shape)
        return dict(boxes=boxes, scores=d[:, 4], cls=d[:, 5].astype(int), masks=None)
    R = resolve(outs, meta)
    levels = [dict(stride=st, box=R["box"][i], cls=R["cls"][i], coef=R["coef"][i] if "coef" in R else None)
              for i, st in enumerate(meta["strides"])]
    b, sc, c = decode_levels(levels, meta["reg_max"], apply_sigmoid=native)[0:3]
    b, s, cl, co = select(b, sc, c, conf, iou, max_det)
    masks = None
    if "proto" in R and want_masks and len(b):
        masks = proto_masks(co, R["proto"], b, sz, r, pad, shape)
    return dict(boxes=boxes_to_orig(b, r, pad, shape), scores=s, cls=cl, masks=masks)


def run_post_letterbox(outs, meta, conf, iou, native=False, max_det=300):
    sz = meta["imgsz"]
    if meta["nms_mode"] == "packed":
        d = parse_nms_by_class(outs["nms"] if "nms" in outs else next(iter(outs.values())), meta["nc"])
        d = d[d[:, 4] > conf]
        return dict(boxes=d[:, :4] * sz, scores=d[:, 4], cls=d[:, 5].astype(int), masks=None)
    R = resolve(outs, meta)
    levels = [dict(stride=st, box=R["box"][i], cls=R["cls"][i], coef=R["coef"][i] if "coef" in R else None)
              for i, st in enumerate(meta["strides"])]
    b, sc, c = decode_levels(levels, meta["reg_max"], apply_sigmoid=native)
    b, s, cl, co = select(b, sc, c, conf, iou, max_det)
    masks = proto_masks(co, R["proto"], b, sz) if "proto" in R and len(b) else None
    return dict(boxes=b, scores=s, cls=cl, masks=masks)
