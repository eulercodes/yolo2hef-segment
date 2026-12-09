<p align="center">
  <img src="assets/banner.svg" alt="yolo2hef-segment" width="100%">
</p>

<p align="center">
  <a href="https://github.com/eulercodes/yolo2hef-segment/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/eulercodes/yolo2hef-segment/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/eulercodes/yolo2hef-segment/actions/workflows/ultralytics-smoke.yml"><img alt="Ultralytics smoke" src="https://github.com/eulercodes/yolo2hef-segment/actions/workflows/ultralytics-smoke.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.10-3.12" src="https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-3776AB?logo=python&logoColor=white">
  <img alt="Targets" src="https://img.shields.io/badge/Hailo-8%20%7C%208L%20%7C%2010H%20%7C%2015H%20%7C%2015L-C084FC">
  <img alt="Status: alpha" src="https://img.shields.io/badge/status-alpha-orange">
</p>

**yolo2hef-segment** takes a YOLOv8 / YOLO11 instance segmentation model from a dataset to a Hailo `.hef` and a ready-to-run Raspberry Pi bundle, with one config file and an explicit stage per step: **train, evaluate, prune, ONNX export and audit, calibration, parse, INT8 quantization, emulator accuracy check, compile, deploy**. Choose the target device (Hailo-8, 8L, 10H, 15H, 15L) at the start; the pipeline selects and checks the matching Dataflow Compiler generation.

> Unofficial community project, not affiliated with or endorsed by Hailo Technologies Ltd. "Hailo" is a trademark of its owner. You need your own Hailo Dataflow Compiler (free developer-zone account).

> **Status: alpha.** Unit tests and a mock end-to-end run on synthetic data pass in CI, and the real-Ultralytics export is checked in a separate workflow, but the pipeline has **not yet been validated against a real Dataflow Compiler or Hailo hardware**. See [Status and known limitations](#status-and-known-limitations). Hardware reports are very welcome.

## Pipeline

```mermaid
flowchart LR
  D[(dataset)] --> T[train .pt] --> P{prune?} --> X[ONNX opset 11 + audit]
  X --> C[calibration set]
  X --> H1[parse -> HAR]
  C --> Q[INT8 optimize -> HAR]
  H1 --> Q --> E[emulator eval: float vs INT8] --> F[compile -> HEF] --> R[deploy bundle]
```

| Stage | Output (in `workdir`) |
|---|---|
| train, eval_pt | `float.pt`, `metrics_float.json` |
| prune (optional) | `pruned.pt`, `prune_stats.json` |
| onnx | `model.onnx`, `endnodes.json` |
| calib | `calib.npy`, `valset.json` |
| parse | `parsed.har`, `layers.json` |
| optimize | `model.alls`, `nms.json`, `optimized.har` |
| eval | `eval_report.json` |
| compile | `<name>.hef`, `compiled.har` |
| bundle | `deploy/` (HEF, `meta.json`, `infer_hailo.py`, `post.py`) |

## Features

- **Pick the device up front** (`hailo8`, `hailo8l`, `hailo10h`, `hailo15h`, `hailo15l`); DFC 3.x vs 5.x mismatches are caught before anything runs.
- **Segmentation head handled end to end:** 3 tensors per stride plus the mask prototype tensor, discovered from the ONNX graph and validated (`4*reg_max`, `nc`, `nm`, proto resolution).
- **Host-side NMS and mask assembly** (no on-chip NMS exists for YOLOv8/11-seg), with box and mask mAP in the emulator check.
- **Honest quantization numbers:** float HAR vs INT8 HAR through identical host post-processing, so the reported delta is quantization only.
- **Structured channel pruning** (Torch-Pruning, experimental) that keeps the head contract; unstructured sparsity is deliberately not offered.
- **Raspberry Pi runtime** with mask overlay and setup scripts.
- **Synthetic-data smoke tests** (polygon labels included) so the plumbing is verifiable without a dataset or Hailo software.

## Quick start

```bash
git clone https://github.com/eulercodes/yolo2hef-segment && cd yolo2hef-segment
./setup_env.sh --apt --dfc-wheel ~/Downloads/hailo_dataflow_compiler-*.whl   # creates .venv-train and .venv-dfc
cp config.yaml my.yaml && $EDITOR my.yaml                                    # device, model, data, imgsz
./run_all.sh my.yaml                                                         # prompts for the device if DEVICE is unset
```

Try it without your own data (synthetic shapes, trains from scratch on CPU):

```bash
yolo2hef-segment synth --out /tmp/shapes --task segment
yolo2hef-segment run -c examples/shapes.yaml --env train      # train -> ONNX -> calibration (no Hailo software)
yolo2hef-segment run -c examples/shapes.yaml --env dfc        # parse -> INT8 -> eval -> HEF (needs the DFC env)
```

On the Raspberry Pi:

```bash
cd runs/exp1/deploy && ./setup_pi.sh hailo8   # or hailo10h
.venv/bin/python infer_hailo.py --source 0 --show
```

## Documentation

| | |
|---|---|
| [Setup](docs/setup.md) | environments, DFC wheel, Raspberry Pi |
| [Device matrix](docs/device-matrix.md) | which DFC generation and runtime per device |
| [Configuration](docs/configuration.md) | every config key |
| [Instance segmentation specifics](docs/segmentation.md) | head contract, outputs, post-processing |
| [Challenges](docs/challenges.md) | everything that goes wrong on the way, and what the pipeline does about it |
| [Troubleshooting](docs/troubleshooting.md) | symptom, cause, fix |
| [Architecture](docs/architecture.md) | stages, artifacts, source layout |
| [Testing](docs/testing.md) | what the tests prove and what they do not |
| [References](docs/references.md) | Hailo docs and papers, with sections |

## Status and known limitations

Tested in CI with synthetic data: end-node discovery, layer mapping, model-script and NMS JSON generation, the NMS retry ladder, decode / NMS / mask assembly, the mAP evaluator, file plumbing from calibration to bundle, packaging.

Not yet verified (the places most likely to need a one-line fix):
1. Real DFC call shapes (`translate_onnx_model`, `optimize`, `infer_context`) and the HN fields `original_names` / `output_layers_order`.
2. Emulator output layout for packed-NMS models (unpacked evaluation does not depend on it).
3. Torch-Pruning on Ultralytics models (experimental; `prune.on_failure: skip` falls back to the float checkpoint).
4. HailoRT Python API naming across versions in `infer_hailo.py`.
5. Compile resource limits for large models.

If a stage fails, the traceback names the exact call; stages re-run independently (`--only <stage>`).

## Related

[yolo2hef-detect](https://github.com/eulercodes/yolo2hef-detect) is the sibling pipeline for the other task, built from the same code base.

## Contributing, license, citation

See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md). MIT licensed ([LICENSE](LICENSE)), copyright (c) 2026 Ehsan Asgharzadeh. Citation metadata is in [CITATION.cff](CITATION.cff).
