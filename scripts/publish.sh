#!/usr/bin/env bash
# Creates the GitHub repo, pushes, and applies description + topics. Needs: git, gh (authenticated).
# The social preview image cannot be set through the API: upload assets/social-preview.png manually
# (Repo > Settings > General > Social preview).
set -euo pipefail
REPO="eulercodes/yolo2hef-segment"
DESC="YOLOv8/YOLO11 instance segmentation to Hailo HEF: train, prune, ONNX, INT8 quantization, compile, with host-side mask decoding, an emulator accuracy check and a Raspberry Pi runtime. Hailo-8/8L/10H/15. Unofficial."
cd "$(dirname "$0")/.."
git init -b main
git add -A
git commit -m "Initial commit: yolo2hef-segment 0.1.0"
gh repo create "$REPO" --public --description "$DESC" --source . --push
gh repo edit "$REPO" --enable-issues --enable-discussions --delete-branch-on-merge
gh repo edit "$REPO" --add-topic hailo
gh repo edit "$REPO" --add-topic hailo-8
gh repo edit "$REPO" --add-topic hailo-8l
gh repo edit "$REPO" --add-topic hailo-10h
gh repo edit "$REPO" --add-topic hailo-15
gh repo edit "$REPO" --add-topic hef
gh repo edit "$REPO" --add-topic dataflow-compiler
gh repo edit "$REPO" --add-topic yolov8
gh repo edit "$REPO" --add-topic yolo11
gh repo edit "$REPO" --add-topic ultralytics
gh repo edit "$REPO" --add-topic instance-segmentation
gh repo edit "$REPO" --add-topic onnx
gh repo edit "$REPO" --add-topic quantization
gh repo edit "$REPO" --add-topic pruning
gh repo edit "$REPO" --add-topic raspberry-pi
gh repo edit "$REPO" --add-topic raspberry-pi-5
gh repo edit "$REPO" --add-topic edge-ai
gh repo edit "$REPO" --add-topic npu
gh repo edit "$REPO" --add-topic computer-vision
gh repo edit "$REPO" --add-topic python
echo "done: https://github.com/$REPO"
echo "next: upload assets/social-preview.png in Settings > General > Social preview"
