#!/usr/bin/env bash
# usage: ./setup_env.sh [--dfc-wheel /path/hailo_dataflow_compiler-X-py3-none-linux_x86_64.whl] [--python python3.10] [--apt]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=python3
WHEEL=""
APT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dfc-wheel) WHEEL="$2"; shift 2;;
    --python) PY="$2"; shift 2;;
    --apt) APT=1; shift;;
    *) echo "unknown arg $1"; exit 1;;
  esac
done
if [[ $APT == 1 ]]; then
  sudo apt-get update
  sudo apt-get install -y python3-venv python3-dev python3-tk graphviz libgraphviz-dev build-essential libgl1
fi
"$PY" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), f"Python 3.10-3.12 required, got {sys.version}"'
[[ "$(uname -m)" == "x86_64" ]] || echo "warning: DFC wheels are Linux x86-64 only; the dfc env will not install here"

"$PY" -m venv "$HERE/.venv-train"
"$HERE/.venv-train/bin/pip" install -U pip wheel
"$HERE/.venv-train/bin/pip" install -r "$HERE/requirements-train.txt"
"$HERE/.venv-train/bin/pip" install -e "${HERE}[train]"

if [[ -n "$WHEEL" ]]; then
  "$PY" -m venv "$HERE/.venv-dfc"
  "$HERE/.venv-dfc/bin/pip" install -U pip wheel
  "$HERE/.venv-dfc/bin/pip" install "$WHEEL"
  "$HERE/.venv-dfc/bin/pip" install -r "$HERE/requirements-dfc.txt"
  "$HERE/.venv-dfc/bin/pip" install --no-deps -e "$HERE"
else
  echo "no --dfc-wheel given: dfc env skipped (download the wheel from the Hailo developer zone, then rerun with --dfc-wheel)"
fi

"$HERE/.venv-train/bin/python" -m yolo2hef_segment doctor || true
if [[ -x "$HERE/.venv-dfc/bin/python" ]]; then "$HERE/.venv-dfc/bin/python" -m yolo2hef_segment doctor || true; fi
echo "next: ./run_all.sh config.yaml"
