import argparse
import sys

from . import config as C
from .devices import DEVICES, dfc_version
from .util import W, log

STAGES = [("train", "T"), ("eval_pt", "T"), ("prune", "T"), ("onnx", "T"), ("calib", "T"),
          ("parse", "D"), ("optimize", "D"), ("eval", "D"), ("compile", "D"), ("bundle", "D")]
NAMES = [s for s, _ in STAGES]


def weights_for(w, cfg):
    for f in ("pruned.pt", "float.pt"):
        if w.p(f).exists():
            return w.p(f)
    raise FileNotFoundError("no float.pt yet; run the train stage (or place a .pt at <workdir>/float.pt)")


def run_stage(name, cfg, w):
    if name == "train":
        from . import train
        train.train(cfg, w)
    elif name == "eval_pt":
        from . import train
        train.eval_pt(cfg, w, w.p("float.pt"), "float")
    elif name == "prune":
        if not cfg["prune"]["enabled"]:
            log("prune disabled, skipping")
            return
        from . import prune, train
        out = prune.run(cfg, w, w.p("float.pt"))
        if out != w.p("float.pt"):
            train.eval_pt(cfg, w, out, "pruned")
    elif name == "onnx":
        from . import onnx_tools
        onnx_tools.run(cfg, w, weights_for(w, cfg))
    elif name == "calib":
        from . import calib
        calib.run(cfg, w)
    elif name == "parse":
        from . import dfc
        dfc.parse(cfg, w)
    elif name == "optimize":
        from . import dfc
        dfc.optimize(cfg, w)
    elif name == "eval":
        from . import dfc
        dfc.evaluate(cfg, w)
    elif name == "compile":
        from . import dfc
        dfc.compile_hef(cfg, w)
    elif name == "bundle":
        from . import dfc
        dfc.bundle(cfg, w)


def cmd_run(a):
    ov = {}
    if a.device:
        ov["device"] = a.device
    cfg = C.load(a.config, ov)
    w = W(cfg)
    lo = NAMES.index(a.start) if a.start else 0
    hi = NAMES.index(a.stop) if a.stop else len(NAMES) - 1
    todo = [s for i, (s, t) in enumerate(STAGES) if lo <= i <= hi and (a.only is None or s in a.only.split(","))]
    if a.env == "train":
        todo = [s for s in todo if dict(STAGES)[s] == "T"]
    elif a.env == "dfc":
        todo = [s for s in todo if dict(STAGES)[s] == "D"]
    log(f"device={cfg['device']} task={cfg['task']} nms={cfg['nms']['mode']} stages={todo}")
    for s in todo:
        log(f"=== {s} ===")
        run_stage(s, cfg, w)


def cmd_synth(a):
    from . import synthetic
    print(synthetic.make(a.out, a.n_train, a.n_val, (a.width, a.height), a.task, a.seed))


def cmd_doctor(a):
    import importlib
    import platform
    print(f"python {platform.python_version()} on {platform.system()} {platform.machine()}")
    for m in ("ultralytics", "torch", "torch_pruning", "onnx", "onnxruntime", "cv2", "numpy", "yaml", "hailo_sdk_client", "hailo_platform"):
        try:
            mod = importlib.import_module(m)
            print(f"  {m:18s} {getattr(mod, '__version__', 'ok')}")
        except Exception as e:
            print(f"  {m:18s} -- ({type(e).__name__})")
    v = dfc_version()
    print(f"DFC: {v}")
    if a.device:
        d = DEVICES[a.device]
        print(f"{a.device}: needs DFC {d['dfc']}.x -> {'OK' if v and int(v.split('.')[0]) == d['dfc'] else 'MISMATCH'}")
    from .util import avail_ram
    print(f"free RAM {avail_ram()/2**30:.1f} GiB (DFC wants 16+)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="yolo2hef-segment")
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("-c", "--config", required=True)
    r.add_argument("--device", choices=list(DEVICES))
    r.add_argument("--env", choices=["train", "dfc", "all"], default="all")
    r.add_argument("--from", dest="start", choices=NAMES)
    r.add_argument("--to", dest="stop", choices=NAMES)
    r.add_argument("--only")
    r.set_defaults(fn=cmd_run)
    sy = sp.add_parser("synth", help="generate a synthetic YOLO dataset (shapes) for smoke tests")
    sy.add_argument("--out", required=True)
    sy.add_argument("--task", choices=["detect", "segment"], default="detect")
    sy.add_argument("--n-train", type=int, default=24)
    sy.add_argument("--n-val", type=int, default=8)
    sy.add_argument("--width", type=int, default=640)
    sy.add_argument("--height", type=int, default=480)
    sy.add_argument("--seed", type=int, default=0)
    sy.set_defaults(fn=cmd_synth)
    d = sp.add_parser("doctor")
    d.add_argument("--device", choices=list(DEVICES))
    d.set_defaults(fn=cmd_doctor)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
