#!/usr/bin/env bash
# Raspberry Pi OS (Bookworm/Trixie). usage: ./setup_pi.sh [hailo8|hailo10h]
set -euo pipefail
DEV="${1:-hailo8}"
sudo apt-get update
sudo apt-get install -y dkms python3-venv python3-opencv python3-numpy python3-picamera2
if [[ "$DEV" == "hailo10h" ]]; then sudo apt-get install -y hailo-h10-all; else sudo apt-get install -y hailo-all; fi
python3 -m venv --system-site-packages "$(dirname "$0")/.venv"
"$(dirname "$0")/.venv/bin/python" -c "import hailo_platform, cv2, numpy; print('hailo_platform OK')" || echo "reboot, then rerun the check"
echo "reboot if this is the first HailoRT install, then: ./check_on_device.sh && .venv/bin/python infer_hailo.py --source 0"
