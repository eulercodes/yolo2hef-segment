#!/usr/bin/env bash
set -euo pipefail
CFG="${1:-config.yaml}"
HERE0="$(cd "$(dirname "$0")" && pwd)"
[[ -x "$HERE0/.venv-train/bin/python" ]] && : "${TRAIN_PY:=$HERE0/.venv-train/bin/python}"
[[ -x "$HERE0/.venv-dfc/bin/python" ]] && : "${DFC_PY:=$HERE0/.venv-dfc/bin/python}"
TRAIN_PY="${TRAIN_PY:-python3}"
DFC_PY="${DFC_PY:-$TRAIN_PY}"
DEVICES=(hailo8 hailo8l hailo10h hailo15h hailo15l)
if [[ -z "${DEVICE:-}" ]]; then
  echo "Target device:"; select d in "${DEVICES[@]}"; do DEVICE="$d"; break; done
fi
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
"$TRAIN_PY" -m yolo2hef_segment run -c "$CFG" --device "$DEVICE" --env train "${@:2}"
if [[ "${DFC_NO_GPU:-0}" == "1" ]]; then export CUDA_VISIBLE_DEVICES=""; fi
"$DFC_PY" -m yolo2hef_segment run -c "$CFG" --device "$DEVICE" --env dfc "${@:2}"
