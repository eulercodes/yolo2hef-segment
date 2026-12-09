import cv2
import numpy as np

IOUV = np.linspace(0.5, 0.95, 10)


def box_iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None] - inter + 1e-9)


def mask_iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    a = a.reshape(len(a), -1).astype(np.float32)
    b = b.reshape(len(b), -1).astype(np.float32)
    inter = a @ b.T
    return inter / (a.sum(1)[:, None] + b.sum(1)[None] - inter + 1e-9)


def match(iou, pcls, gcls):
    ok = np.zeros((iou.shape[0], 10), bool)
    if not iou.size:
        return ok
    iou = iou * (gcls[None, :] == pcls[:, None])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if len(m):
            m = np.c_[m, iou[m[:, 0], m[:, 1]]]
            m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            ok[m[:, 0].astype(int), i] = True
    return ok


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def ap_table(tp, conf, pcls, tcls):
    o = np.argsort(-conf)
    tp, pcls = tp[o], pcls[o]
    classes = np.unique(tcls)
    aps = np.zeros((len(classes), 10))
    for ci, c in enumerate(classes):
        m = pcls == c
        nl = (tcls == c).sum()
        if not m.any() or not nl:
            continue
        tpc = tp[m].cumsum(0)
        fpc = (1 - tp[m]).cumsum(0)
        rec, prec = tpc / (nl + 1e-16), tpc / (tpc + fpc)
        for j in range(10):
            aps[ci, j] = compute_ap(rec[:, j], prec[:, j])
    return aps


class Evaluator:
    def __init__(self, seg=False):
        self.seg = seg
        self.tpb, self.tpm, self.conf, self.pcls, self.tcls = [], [], [], [], []

    def add(self, pred, gt):
        self.tcls.append(gt["cls"])
        n = len(pred["scores"])
        if not n:
            return
        self.conf.append(pred["scores"])
        self.pcls.append(pred["cls"])
        self.tpb.append(match(box_iou(pred["boxes"], gt["boxes"]), pred["cls"], gt["cls"]))
        if self.seg:
            pm = pred["masks"] if pred["masks"] is not None else np.zeros((n,) + gt["masks"].shape[1:], bool)
            self.tpm.append(match(mask_iou(pm, gt["masks"]), pred["cls"], gt["cls"]))

    def result(self):
        tcls = np.concatenate(self.tcls) if self.tcls else np.zeros(0)
        if not self.conf:
            return dict(box_map50=0.0, box_map=0.0, **(dict(mask_map50=0.0, mask_map=0.0) if self.seg else {}))
        conf, pcls = np.concatenate(self.conf), np.concatenate(self.pcls)
        a = ap_table(np.concatenate(self.tpb), conf, pcls, tcls)
        out = dict(box_map50=float(a[:, 0].mean()), box_map=float(a.mean()))
        if self.seg:
            m = ap_table(np.concatenate(self.tpm), conf, pcls, tcls)
            out.update(mask_map50=float(m[:, 0].mean()), mask_map=float(m.mean()))
        return out


def load_gt(rows, shape, r, pad, imgsz, seg):
    H, W = shape[:2]
    cls, boxes, masks = [], [], []
    for row in rows:
        c, v = int(row[0]), np.asarray(row[1:], np.float32)
        if len(v) == 4:
            xc, yc, w, h = v
            xy = np.array([[xc - w / 2, yc - h / 2], [xc + w / 2, yc + h / 2]], np.float32)
            poly = np.array([[xc - w / 2, yc - h / 2], [xc + w / 2, yc - h / 2], [xc + w / 2, yc + h / 2], [xc - w / 2, yc + h / 2]], np.float32)
        else:
            poly = v.reshape(-1, 2)
            xy = np.stack([poly.min(0), poly.max(0)])
        px = poly * [W, H] * r + [pad[0], pad[1]]
        b = (xy * [W, H] * r + [pad[0], pad[1]]).reshape(-1)
        cls.append(c)
        boxes.append(b)
        if seg:
            m = np.zeros((imgsz, imgsz), np.uint8)
            cv2.fillPoly(m, [np.round(px).astype(np.int32)], 1)
            masks.append(m.astype(bool))
    gt = dict(cls=np.asarray(cls, np.int64), boxes=np.asarray(boxes, np.float32).reshape(-1, 4))
    if seg:
        gt["masks"] = np.stack(masks) if masks else np.zeros((0, imgsz, imgsz), bool)
    return gt
