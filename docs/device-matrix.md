# Device matrix

Set `device:` in `config.yaml`, pass `--device`, or let `run_all.sh` prompt.

| device | DFC branch (tested) | typical hardware |
|---|---|---|
| `hailo8` | 3.x (3.34.0) | RPi AI HAT+ 26 TOPS, M.2 |
| `hailo8l` | 3.x (3.34.0) | RPi AI HAT+ 13 TOPS, AI Kit |
| `hailo10h` | 5.x (5.5.0) | RPi AI HAT+ 2, M.2 |
| `hailo15h`, `hailo15l` | 5.x (5.5.0) | Hailo-15 vision processors |

A HEF only runs on the architecture it was compiled for, and the DFC generation must match: DFC 3.34 rejects `hailo10h`/`hailo15*`, DFC 5.5 rejects `hailo8l` and treats `hailo8` as legacy (needs `allow_hailo8()`, not wired here). `yolo2hef_segment` checks this before parsing. The Model Zoo `master` branch is Hailo-10/15 only; Hailo-8/8L use the Model Zoo v2.x branch with DFC 3.x. This pipeline calls the DFC Python API directly, so it does not depend on the Model Zoo at all (the Model Zoo is useful as a reference for `.alls` and NMS JSON files).