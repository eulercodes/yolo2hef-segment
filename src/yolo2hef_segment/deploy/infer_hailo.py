import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import post
from common import letterbox


class HailoModel:
    def __init__(self, hef, meta):
        from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice
        self.meta, self.sz = meta, meta["imgsz"]
        p = VDevice.create_params()
        p.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        self.vd = VDevice(p)
        self.im = self.vd.create_infer_model(str(hef))
        self.im.set_batch_size(1)
        self.im.input().set_format_type(FormatType.UINT8)
        outs = getattr(self.im, "outputs", None)
        self.out_names = [o.name for o in outs] if outs else list(self.im.output_names)
        for n in self.out_names:
            self.im.output(n).set_format_type(FormatType.FLOAT32)
        self._cm = self.im.configure()
        self.cim = self._cm.__enter__()
        self.bufs = {n: np.empty(self.im.output(n).shape, dtype=np.float32) for n in self.out_names}

    def __call__(self, rgb_u8):
        b = self.cim.create_bindings()
        b.input().set_buffer(np.ascontiguousarray(rgb_u8))
        for n, buf in self.bufs.items():
            b.output(n).set_buffer(buf)
        self.cim.run([b], 10000)
        return {n: np.array(b.output(n).get_buffer()) for n in self.out_names}

    def close(self):
        self._cm.__exit__(None, None, None)


def draw(img, res, names):
    rng = np.random.RandomState(0)
    cols = rng.randint(60, 255, (len(names), 3)).tolist()
    for i, (b, s, c) in enumerate(zip(res["boxes"], res["scores"], res["cls"])):
        col = cols[int(c) % len(cols)]
        if res["masks"] is not None and i < len(res["masks"]):
            m = res["masks"][i]
            img[m] = (0.5 * img[m] + 0.5 * np.array(col)).astype(np.uint8)
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"{names[int(c)]} {s:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return img


def frames(src, picam):
    if picam:
        from picamera2 import Picamera2
        cam = Picamera2()
        cam.configure(cam.create_preview_configuration(main={"format": "RGB888", "size": (1280, 720)}))
        cam.start()
        while True:
            yield cam.capture_array()[:, :, ::-1].copy()
    p = Path(src)
    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        yield cv2.imread(src)
        return
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", default=None)
    ap.add_argument("--meta", default="meta.json")
    ap.add_argument("--source", default="0")
    ap.add_argument("--picamera2", action="store_true")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--iou", type=float, default=None)
    ap.add_argument("--save", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--max-det", type=int, default=100)
    a = ap.parse_args()
    meta = json.loads(Path(a.meta).read_text())
    conf = a.conf if a.conf is not None else meta["nms"]["score_th"]
    iou = a.iou if a.iou is not None else meta["nms"]["iou_th"]
    m = HailoModel(a.hef or Path(a.meta).with_name(meta["hef"]), meta)
    writer, n, t0 = None, 0, time.time()
    try:
        for f in frames(a.source, a.picamera2):
            lb, r, pad = letterbox(f, meta["imgsz"])
            outs = m(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB))
            res = post.run_post(outs, meta, r, pad, f.shape[:2], conf, iou, max_det=a.max_det)
            vis = draw(f.copy(), res, meta["names"])
            n += 1
            if n % 30 == 0:
                print(f"{n / (time.time() - t0):.1f} FPS, {len(res['scores'])} det")
            if a.save:
                if f.shape[0] and a.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    cv2.imwrite(a.save, vis)
                else:
                    writer = writer or cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
            if a.show:
                cv2.imshow("hailo", vis)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        if writer:
            writer.release()
        m.close()


if __name__ == "__main__":
    main()
