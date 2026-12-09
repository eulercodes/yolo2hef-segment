import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for p in (root, root / "src"):
    if p.exists():
        sys.path.insert(0, str(p))
sys.path.insert(0, str(Path(__file__).resolve().parent))
