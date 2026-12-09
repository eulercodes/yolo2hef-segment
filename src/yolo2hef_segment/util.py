import json
import os
from pathlib import Path


def log(msg):
    print(f"[yolo2hef] {msg}", flush=True)


class W:
    def __init__(self, cfg):
        self.root = Path(cfg["workdir"]).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def p(self, *a):
        return self.root.joinpath(*a)


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def jload(path):
    return json.loads(Path(path).read_text())


def avail_ram():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 8 << 30
