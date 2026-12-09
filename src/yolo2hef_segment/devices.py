import importlib.metadata as md
import sys

DEVICES = {
    "hailo8":   dict(dfc=3, dfc_tested="3.34.0", product="Hailo-8 (RPi AI HAT+ 26 TOPS, M.2)"),
    "hailo8l":  dict(dfc=3, dfc_tested="3.34.0", product="Hailo-8L (RPi AI HAT+ 13 TOPS, AI Kit)"),
    "hailo10h": dict(dfc=5, dfc_tested="5.5.0",  product="Hailo-10H (RPi AI HAT+ 2, M.2)"),
    "hailo15h": dict(dfc=5, dfc_tested="5.5.0",  product="Hailo-15H (vision processor)"),
    "hailo15l": dict(dfc=5, dfc_tested="5.5.0",  product="Hailo-15L (vision processor)"),
}


def dfc_version():
    for pkg in ("hailo-dataflow-compiler", "hailo_dataflow_compiler"):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return None


def check_dfc(device):
    d = DEVICES[device]
    v = dfc_version()
    if v is None:
        raise RuntimeError("Hailo Dataflow Compiler not installed in this interpreter (wheel from hailo.ai developer zone; "
                           f"need {d['dfc']}.x for {device})")
    if int(v.split(".")[0]) != d["dfc"]:
        raise RuntimeError(f"{device} needs DFC {d['dfc']}.x, found {v}. DFC 3.x rejects hailo10h/15, DFC 5.x rejects hailo8/8l.")
    if v != d["dfc_tested"]:
        print(f"[yolo2hef] warning: DFC {v}, tested target {d['dfc_tested']}", file=sys.stderr)
    return v
