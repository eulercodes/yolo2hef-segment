import re
import shutil

from .util import jdump, log

REG = re.compile(r"^/model\.(\d+)/cv2\.(\d+)/cv2\.\2\.2/Conv$")
CLS = re.compile(r"^/model\.(\d+)/cv3\.(\d+)/cv3\.\2\.2/Conv$")
COEF = re.compile(r"^/model\.(\d+)/cv4\.(\d+)/cv4\.\2\.2/Conv$")
POST_OPS = {"NonMaxSuppression", "TopK", "GatherND", "ScatterND", "GatherElements", "Loop", "If", "NonZero"}


def export(cfg, w, weights):
    from ultralytics import YOLO
    y = YOLO(str(weights))
    p = y.export(format="onnx", imgsz=cfg["imgsz"], opset=cfg["onnx"]["opset"], simplify=cfg["onnx"]["simplify"],
                 dynamic=False, batch=1)
    dst = w.p("model.onnx")
    shutil.copy(p, dst)
    names = y.names if isinstance(y.names, dict) else dict(enumerate(y.names))
    log(f"onnx -> {dst}")
    return dst, {int(k): v for k, v in names.items()}


def _conv_out(g_init, node):
    wt = g_init.get(node.input[1])
    return int(wt.dims[0]) if wt is not None else None


def analyze(onnx_path, task, imgsz, names=None):
    import onnx
    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    opset = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
    g = m.graph
    init = {i.name: i for i in g.initializer}
    byname = {n.name: n for n in g.node}
    prod = {o: n for n in g.node for o in n.output}

    def pick(rx):
        hits = sorted(((int(rx.match(n.name).group(2)), n) for n in g.node if rx.match(n.name)), key=lambda t: t[0])
        return [n for _, n in hits]

    reg, cls = pick(REG), pick(CLS)
    coef = pick(COEF) if task == "segment" else []
    if len(reg) != 3 or len(cls) != 3 or (task == "segment" and len(coef) != 3):
        raise RuntimeError(f"head nodes not found by name (reg={len(reg)} cls={len(cls)} coef={len(coef)}). "
                           "Open model.onnx in Netron and compare with the DFC parse log hint "
                           "'these end node names should be used'.")
    rc, cc = [_conv_out(init, n) for n in reg], [_conv_out(init, n) for n in cls]
    if len(set(rc)) != 1 or len(set(cc)) != 1:
        raise RuntimeError(f"inconsistent head channels reg={rc} cls={cc}")
    nc, reg_ch = cc[0], rc[0]
    if reg_ch % 4:
        raise RuntimeError(f"box branch channels {reg_ch} not 4*reg_max")
    info = dict(input_name=g.input[0].name, imgsz=imgsz, opset=opset, nc=nc, reg_max=reg_ch // 4,
                strides=[8, 16, 32], reg=[n.name for n in reg], cls=[n.name for n in cls], coef=[], proto=None, nm=None)
    ends = []
    if task == "segment":
        cm = [_conv_out(init, n) for n in coef]
        if len(set(cm)) != 1:
            raise RuntimeError(f"inconsistent coef channels {cm}")
        info["nm"] = cm[0]
        info["coef"] = [n.name for n in coef]
        if len(g.output) < 2:
            raise RuntimeError("segmentation ONNX must have a proto output (output1)")
        pn = prod.get(g.output[1].name)
        if pn is None:
            raise RuntimeError("cannot find proto producer")
        info["proto"] = pn.name
    for i in range(3):
        ends += [info["reg"][i], info["cls"][i]] + ([info["coef"][i]] if task == "segment" else [])
    if info["proto"]:
        ends.append(info["proto"])
    info["end_nodes"] = ends

    anc, stack = set(), [byname[e] for e in ends]
    while stack:
        n = stack.pop()
        if n.name in anc:
            continue
        anc.add(n.name)
        stack += [prod[i] for i in n.input if i in prod]
    bad = sorted({byname[a].op_type for a in anc if byname[a].op_type in POST_OPS})
    if bad:
        raise RuntimeError(f"unsupported/post-processing ops inside cut graph: {bad}")
    ops = {}
    for a in anc:
        ops[byname[a].op_type] = ops.get(byname[a].op_type, 0) + 1
    info["cut_graph_ops"] = dict(sorted(ops.items()))
    info["names"] = names or {}
    if opset != 11:
        log(f"warning: ONNX opset {opset} (Hailo reference flows use 11)")
    return info


def run(cfg, w, weights):
    path, names = export(cfg, w, weights)
    info = analyze(path, cfg["task"], cfg["imgsz"], names)
    jdump(info, w.p("endnodes.json"))
    log(f"end nodes: {info['end_nodes']}")
    return info
