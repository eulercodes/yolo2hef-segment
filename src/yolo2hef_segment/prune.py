import inspect

from .util import log


def _ignored(model):
    import torch
    from ultralytics.nn.modules import C2f, Segment
    head = model.model[-1]
    ig = [head.dfl] if hasattr(head, "dfl") else []
    for n in ("cv2", "cv3", "cv4"):
        if hasattr(head, n):
            ig += [s[-1] for s in getattr(head, n)]
    if isinstance(head, Segment):
        ig.append(head.proto.cv3.conv)
    # C2f (and its subclass C3k2 in YOLO11) split cv1's output with chunk(); torch-pruning maps the
    # channel indices through that split and the Concat layers incorrectly (IndexError: index 384 is
    # out of bounds for dimension 0 with size 256). Keep cv1's output channels intact; the bottleneck
    # and cv2 are still pruned.
    ig += [m.cv1 for m in model.modules() if isinstance(m, C2f)]
    # YOLO11 attention blocks (C2PSA) are not prunable by torch-pruning (graph tracing exhausts memory).
    for m in model.modules():
        if type(m).__name__ in ("C2PSA", "PSABlock", "Attention"):
            ig += [c for c in m.modules() if isinstance(c, torch.nn.Conv2d)]
    seen, out = set(), []
    for m in ig:
        if id(m) not in seen:
            seen.add(id(m))
            out.append(m)
    return out


def structured_prune(cfg, weights):
    import torch
    import torch_pruning as tp
    from ultralytics import YOLO

    p = cfg["prune"]
    model = YOLO(str(weights)).model.float().cpu()
    for q in model.parameters():
        q.requires_grad_(True)
    model.train()
    ex = torch.randn(1, 3, cfg["imgsz"], cfg["imgsz"])
    macs0, par0 = tp.utils.count_ops_and_params(model, ex)
    imp_cls = getattr(tp.importance, "GroupMagnitudeImportance", None) or tp.importance.MagnitudeImportance
    imp = imp_cls(p=2)
    kw = dict(importance=imp, iterative_steps=1, ignored_layers=_ignored(model), round_to=p["round_to"])
    pcls = getattr(tp.pruner, "BasePruner", None) or tp.pruner.MagnitudePruner
    sig = inspect.signature(pcls.__init__).parameters
    kw["pruning_ratio" if "pruning_ratio" in sig else "ch_sparsity"] = p["ratio"]
    pr = pcls(model, ex, **kw)
    pr.step()
    macs1, par1 = tp.utils.count_ops_and_params(model, ex)
    log(f"pruned: MACs {macs0/1e9:.2f}G -> {macs1/1e9:.2f}G, params {par0/1e6:.2f}M -> {par1/1e6:.2f}M")
    return model, dict(macs_before=macs0, macs_after=macs1, params_before=par0, params_after=par1)


def finetune(cfg, w, model):
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.models.yolo.segment import SegmentationTrainer
    p, t = cfg["prune"], cfg["train"]
    T = SegmentationTrainer if cfg["task"] == "segment" else DetectionTrainer
    ov = dict(model=cfg["model"], data=cfg["data"], imgsz=cfg["imgsz"], epochs=p["finetune_epochs"], batch=t["batch"],
              device=t["device"], workers=t["workers"], project=str(w.p()), name="prune_ft", exist_ok=True,
              optimizer="AdamW", lr0=p["finetune_lr"], warmup_epochs=1, patience=0, pretrained=False)
    tr = T(overrides=ov)
    tr.model = model
    tr.train()
    return tr.best


def run(cfg, w, weights):
    import shutil

    from .util import jdump
    try:
        model, stats = structured_prune(cfg, weights)
        best = finetune(cfg, w, model)
    except Exception as e:
        if cfg["prune"]["on_failure"] == "skip":
            log(f"prune failed ({type(e).__name__}: {e}); continuing with float checkpoint")
            return weights
        raise
    dst = w.p("pruned.pt")
    shutil.copy(best, dst)
    jdump(stats, w.p("prune_stats.json"))
    return dst
