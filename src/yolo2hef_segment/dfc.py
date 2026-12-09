import json
import shutil
import tarfile
from pathlib import Path

import cv2
import numpy as np

from . import post
from .common import letterbox
from .devices import check_dfc
from .metrics import Evaluator, load_gt
from .util import avail_ram, jdump, jload, log


def short(n):
    return n.split("/", 1)[1] if "/" in n else n


def _runner(cfg, har=None):
    from hailo_sdk_client import ClientRunner
    return ClientRunner(har=str(har)) if har else ClientRunner(hw_arch=cfg["device"])


def hn_from_har(path):
    with tarfile.open(path) as t:
        for m in t.getmembers():
            if m.name.endswith(".hn"):
                return json.load(t.extractfile(m))
    raise RuntimeError(f"no .hn inside {path}")


def hn_from_runner(r):
    for fn in ("get_hn_dict", "get_hn"):
        if hasattr(r, fn):
            h = getattr(r, fn)()
            return json.loads(h) if isinstance(h, str) else h
    raise RuntimeError("cannot read HN from runner")


def get_hn(har, runner=None):
    try:
        return hn_from_har(har)
    except Exception as e:
        log(f"HAR tar read failed ({e}); trying runner API")
        return hn_from_runner(runner or _runner({}, har))


def _shape_fallback(hn, info):
    order = hn["net_params"]["output_layers_order"]
    sh = {n: hn["layers"][n].get("output_shapes", [[None]])[0][-3:] for n in order}
    out = dict(reg=[None] * 3, cls=[None] * 3, coef=[None] * 3 if info["coef"] else [], proto=None)
    chan = dict(reg=4 * info["reg_max"], cls=info["nc"], coef=info["nm"])
    if len({chan[k] for k in chan if chan[k]}) != len([chan[k] for k in chan if chan[k]]):
        raise RuntimeError("ambiguous channel counts (nc == 4*reg_max or nc == nm); original_names mapping required")
    for n, (h, _, c) in sh.items():
        for i, s in enumerate(info["strides"]):
            if h == info["imgsz"] // s:
                for k in ("reg", "cls", "coef"):
                    if info[k] and c == chan[k]:
                        out[k][i] = n
        if info["proto"] and h == info["imgsz"] // 4 and c == info["nm"]:
            out["proto"] = n
    return out


def map_layers(hn, info):
    order = hn.get("net_params", {}).get("output_layers_order", [])
    by = {}
    for ln, l in hn["layers"].items():
        for o in l.get("original_names") or []:
            by.setdefault(o, []).append(ln)

    def find(node):
        c = by.get(node)
        if not c:
            return None
        hit = [x for x in c if x in order]
        return (hit or c)[-1]
    res = {k: [find(n) for n in info[k]] for k in ("reg", "cls", "coef")}
    res["proto"] = find(info["proto"]) if info["proto"] else None
    bad = any(None in res[k] for k in ("reg", "cls", "coef")) or (info["proto"] and not res["proto"])
    if bad:
        log("original_names mapping incomplete, using output-shape fallback")
        res = _shape_fallback(hn, info)
    flat = res["reg"] + res["cls"] + res["coef"] + ([res["proto"]] if res["proto"] else [])
    if None in flat or len(set(flat)) != len(flat):
        raise RuntimeError(f"cannot map ONNX end nodes to HN layers: {res}")
    res["output_order"] = order
    return res


def nms_json(cfg, info, L, variant, net):
    pre = f"{net}/" if variant == "json_prefixed" else ""
    dec = []
    for i, s in enumerate(info["strides"]):
        num = "".join(ch for ch in short(L["reg"][i]) if ch.isdigit()) or str(s)
        dec.append(dict(name=f"{pre}bbox_decoder{num}", stride=s, reg_layer=pre + short(L["reg"][i]), cls_layer=pre + short(L["cls"][i])))
    n = cfg["nms"]
    return dict(nms_scores_th=n["score_th"], nms_iou_th=n["iou_th"], image_dims=[cfg["imgsz"], cfg["imgsz"]],
                max_proposals_per_class=n["max_per_class"], classes=info["nc"], regression_length=info["reg_max"],
                background_removal=False, background_removal_index=0, bbox_decoders=dec)


def make_alls(cfg, L, nms_path, variant, n_calib):
    q = cfg["quant"]
    cal = min(q["calibset_size"], n_calib)
    fds = min(q["finetune_dataset_size"], n_calib)
    s = ["normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])",
         f"model_optimization_flavor(optimization_level={q['optimization_level']}, compression_level={q['compression_level']})",
         f"model_optimization_config(calibration, batch_size={q['batch_size']}, calibset_size={cal})"]
    if q["finetune_epochs"] > 0 and q["optimization_level"] >= 2:
        s.append(f"post_quantization_optimization(finetune, policy=enabled, dataset_size={fds}, "
                 f"epochs={q['finetune_epochs']}, learning_rate={q['finetune_lr']})")
    s += [f"change_output_activation({short(l)}, sigmoid)" for l in L["cls"]]
    if q["output_a16"]:
        outs = L["reg"] + L["cls"] + L["coef"] + ([L["proto"]] if L["proto"] else [])
        s += [f"quantization_param({short(l)}, precision_mode=a16_w16)" for l in outs]
    if cfg["nms"]["mode"] == "packed":
        s.append(f'nms_postprocess("{nms_path}", meta_arch=yolov8, engine=cpu)' if variant != "auto"
                 else "nms_postprocess(meta_arch=yolov8, engine=cpu)")
    if q["compiler_optimization_max"]:
        s.append("performance_param(compiler_optimization_level=max)")
    s += q["extra_alls"]
    return "\n".join(s) + "\n"


def parse(cfg, w):
    check_dfc(cfg["device"])
    en = jload(w.p("endnodes.json"))
    sz = cfg["imgsz"]
    r = _runner(cfg)
    r.translate_onnx_model(str(w.p("model.onnx")), cfg["name"], start_node_names=[en["input_name"]],
                                 end_node_names=en["end_nodes"], net_input_shapes={en["input_name"]: [1, 3, sz, sz]})
    har = w.p("parsed.har")
    r.save_har(str(har))
    hn = get_hn(har, r)
    L = map_layers(hn, en)
    jdump(L, w.p("layers.json"))
    log(f"parsed -> {har}; layers: {L}")


def _calib(cfg, w):
    a = np.load(w.p("calib.npy"), mmap_mode="r")
    per = cfg["imgsz"] ** 2 * 3 * 4
    n = min(len(a), max(64, int(0.4 * avail_ram() / per)))
    if n < len(a):
        log(f"RAM cap: using {n}/{len(a)} calibration images")
    return np.asarray(a[:n], dtype=np.float32)


def optimize(cfg, w):
    check_dfc(cfg["device"])
    en, L = jload(w.p("endnodes.json")), jload(w.p("layers.json"))
    data = _calib(cfg, w)
    variants = ["json_short", "json_prefixed", "auto"] if cfg["nms"]["mode"] == "packed" else ["plain"]
    last = None
    for v in variants:
        nms_path = w.p("nms.json")
        if v.startswith("json"):
            jdump(nms_json(cfg, en, L, v, cfg["name"]), nms_path)
        alls = make_alls(cfg, L, str(nms_path), v, len(data))
        w.p("model.alls").write_text(alls)
        log(f"optimize variant={v}\n{alls}")
        try:
            r = _runner(cfg, w.p("parsed.har"))
            r.load_model_script(alls)
            r.optimize(data)
            r.save_har(str(w.p("optimized.har")))
            w.p("nms_variant.txt").write_text(v)
            return
        except Exception as e:
            last = e
            if "nms" not in (type(e).__name__ + str(e)).lower():
                raise
            log(f"variant {v} failed on NMS config: {type(e).__name__}: {e}")
    raise last


def _batches(samples, cfg, native, bs=8):
    sz = cfg["imgsz"]
    for i in range(0, len(samples), bs):
        imgs, meta = [], []
        for s in samples[i:i + bs]:
            im = cv2.imread(s["image"])
            if im is None:
                continue
            lb, r, pad = letterbox(im, sz)
            x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32)
            imgs.append(x / 255.0 if native else x)
            meta.append((im.shape, r, pad, s["labels"]))
        if imgs:
            yield np.stack(imgs), meta


def _split_batch(res, order, B, mode):
    if mode == "packed":
        if len(res) != B and len(res) == 1:
            res = res[0]
        if len(res) != B:
            raise RuntimeError(f"unexpected NMS emulator output layout: type={type(res)} len={len(res)} (B={B}); adapt dfc._split_batch")
        return [dict(nms=res[b]) for b in range(B)]
    res = [res] if isinstance(res, np.ndarray) else list(res)
    if len(res) != len(order):
        raise RuntimeError(f"emulator returned {len(res)} outputs, HN lists {len(order)}")
    return [{n: res[k][b] for k, n in enumerate(order)} for b in range(B)]


def _eval_one(cfg, w, har, native, meta):
    from hailo_sdk_client import InferenceContext
    vs = jload(w.p("valset.json"))["samples"]
    r = _runner(cfg, har)
    order = get_hn(har, r)["net_params"]["output_layers_order"]
    packed = (not native) and cfg["nms"]["mode"] == "packed"
    m = dict(meta, nms_mode="packed" if packed else "unpacked")
    ev = Evaluator(seg=cfg["task"] == "segment")
    conf = cfg["nms"]["score_th"] if packed else cfg["eval"]["conf"]
    ctx = InferenceContext.SDK_NATIVE if native else InferenceContext.SDK_QUANTIZED
    with r.infer_context(ctx) as c:
        for x, ms in _batches(vs, cfg, native):
            res = r.infer(c, x)
            for outs, (shape, rr, pad, rows) in zip(_split_batch(res, order, len(x), "packed" if packed else "raw"), ms):
                pred = post.run_post_letterbox(outs, m, conf, cfg["eval"]["iou"], native=native)
                ev.add(pred, load_gt(rows, shape, rr, pad, cfg["imgsz"], cfg["task"] == "segment"))
    return ev.result()


def build_meta(cfg, w):
    en, L = jload(w.p("endnodes.json")), jload(w.p("layers.json"))
    names = {int(k): v for k, v in en["names"].items()}
    meta = dict(task=cfg["task"], device=cfg["device"], net=cfg["name"], hef=f"{cfg['name']}.hef", imgsz=cfg["imgsz"],
                nc=en["nc"], names=[names.get(i, str(i)) for i in range(en["nc"])], reg_max=en["reg_max"], nm=en["nm"],
                strides=en["strides"], nms_mode=cfg["nms"]["mode"],
                nms=dict(score_th=cfg["nms"]["score_th"], iou_th=cfg["nms"]["iou_th"], max_per_class=cfg["nms"]["max_per_class"]),
                outputs=dict(box=L["reg"], cls=L["cls"], coef=L["coef"], proto=L["proto"]),
                cls_has_sigmoid=True)
    if cfg["nms"]["mode"] == "packed":
        meta["outputs"]["nms"] = f"{cfg['name']}/yolov8_nms_postprocess"
    return meta


def evaluate(cfg, w):
    check_dfc(cfg["device"])
    meta = build_meta(cfg, w)
    rep = {}
    if cfg["eval"]["native"]:
        rep["native_float"] = _eval_one(cfg, w, w.p("parsed.har"), True, dict(meta, nms_mode="unpacked"))
    rep["quantized"] = _eval_one(cfg, w, w.p("optimized.har"), False, meta)
    if "native_float" in rep:
        rep["retention"] = {k: (rep["quantized"][k] / rep["native_float"][k] if rep["native_float"][k] else None) for k in rep["quantized"]}
    jdump(rep, w.p("eval_report.json"))
    log(f"emulator eval: {rep}")
    return rep


def compile_hef(cfg, w):
    check_dfc(cfg["device"])
    r = _runner(cfg, w.p("optimized.har"))
    hef = r.compile()
    out = w.p(f"{cfg['name']}.hef")
    out.write_bytes(hef)
    r.save_har(str(w.p("compiled.har")))
    log(f"HEF -> {out} ({out.stat().st_size/1e6:.1f} MB) for {cfg['device']}")
    return out


def bundle(cfg, w):
    d = w.p("deploy")
    d.mkdir(exist_ok=True)
    shutil.copy(w.p(f"{cfg['name']}.hef"), d)
    jdump(build_meta(cfg, w), d / "meta.json")
    pk = Path(__file__).parent
    for f in ("common.py", "post.py"):
        shutil.copy(pk / f, d / f)
    for f in (pk / "deploy").glob("*"):
        shutil.copy(f, d / f.name)
    for f in ("model.alls", "nms.json", "eval_report.json", "layers.json", "endnodes.json"):
        if w.p(f).exists():
            shutil.copy(w.p(f), d / f)
    log(f"deploy bundle -> {d}")
