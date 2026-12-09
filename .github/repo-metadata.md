# Repository metadata (copy into GitHub)

| Field | Value |
|---|---|
| Name | `yolo2hef-segment` |
| Owner | `eulercodes` |
| Description | YOLOv8/YOLO11 instance segmentation to Hailo HEF: train, prune, ONNX, INT8 quantization, compile, with host-side mask decoding, an emulator accuracy check and a Raspberry Pi runtime. Hailo-8/8L/10H/15. Unofficial. |
| Website | https://github.com/eulercodes/yolo2hef-segment/tree/main/docs |
| Visibility | public |
| Topics | `hailo`, `hailo-8`, `hailo-8l`, `hailo-10h`, `hailo-15`, `hef`, `dataflow-compiler`, `yolov8`, `yolo11`, `ultralytics`, `instance-segmentation`, `onnx`, `quantization`, `pruning`, `raspberry-pi`, `raspberry-pi-5`, `edge-ai`, `npu`, `computer-vision`, `python` |
| Social preview | upload `assets/social-preview.png` (1280x640) in Settings > General > Social preview |
| License | MIT |

`scripts/publish.sh` creates the repo, pushes, and applies description and topics with the `gh` CLI. The social preview is the only manual step (GitHub has no API for it).

Suggested settings: enable Issues and Discussions; branch protection on `main` requiring the `lint`, `test (3.10)`, `test (3.11)`, `test (3.12)`, `package` and `shellcheck` checks; squash merge; delete branches on merge.
