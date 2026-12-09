# Testing

## What runs where

| Suite | Needs | What it proves |
|---|---|---|
| `tests/test_core.py` | numpy, onnx, opencv, pytest | end-node discovery and head validation on synthetic Ultralytics-named ONNX graphs; layer mapping (names and shape fallback); model-script and NMS JSON generation; DFL decode, NMS, mask assembly; NMS buffer parsing; mAP evaluator; config and device rules |
| `tests/test_e2e_mock.py` | same | `calib` -> `parse` -> `optimize` -> `eval` -> `compile` -> `bundle` on a **synthetic shapes dataset** with a stub `ClientRunner`, in `segment` unpacked mode (plus packed NMS for detection) |
| `tests/real/` (`pytest -m ultralytics`) | torch, ultralytics | real train -> export (opset 11) -> end-node discovery on the actual exported graph, YOLOv8 and YOLO11; structured-pruning smoke (`-m prune`, experimental) |

## The mock end-to-end test

`yolo2hef_segment synth` draws circles, squares and triangles on noisy backgrounds and writes a YOLO dataset (boxes for detection, polygons for segmentation). The stub DFC then plays an *oracle*: for every validation image it encodes the ground truth into the raw head tensors a real model would emit (DFL distributions, class logits, mask coefficients and prototypes, or the by-class NMS buffer), optionally with noise to imitate quantization error.

Because the oracle is built from the labels, the test checks the **plumbing and the maths**, not model quality: letterbox transform of labels, label parsing, output-name and shape resolution, sigmoid handling in native vs quantized mode, decode, NMS, mask assembly, mAP, report files, bundle contents. The float pass must reach box mAP50 > 0.95 and the noisy pass must land strictly below it.

## What this does not prove

- That the real DFC accepts the calls and field names used in `dfc.py` (assumptions are listed in the README status section).
- Accuracy of any trained model, INT8 behavior on real weights, or throughput on hardware.

## Running

```bash
pip install -e ".[test]" && pytest -q                       # fast, no Hailo software
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[train,test]" && pytest -q -m ultralytics tests/real
```

CI: `ci.yml` (lint, shellcheck, tests on 3.10-3.12, packaging), `ultralytics-smoke.yml` (real Ultralytics, weekly and on relevant PRs), `codeql.yml`.
