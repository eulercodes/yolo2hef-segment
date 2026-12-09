# Architecture

One config file, one command per environment, from dataset to a `.hef` plus a Raspberry Pi runtime bundle.

```
train -> eval_pt -> [prune + finetune] -> onnx (export, graph audit, end-node discovery) -> calib
      -> parse (HAR) -> optimize (INT8 quantization, NMS) -> eval (emulator) -> compile (HEF) -> bundle (deploy/)
```

Stage ownership (two interpreters, see 3):

| stage | env | output in `<workdir>` |
|---|---|---|
| train | train | `float.pt` (best checkpoint, kept as the master artifact) |
| eval_pt | train | `metrics_float.json` |
| prune | train | `pruned.pt`, `prune_stats.json`, `metrics_pruned.json` (optional) |
| onnx | train | `model.onnx` (opset 11, static, batch 1), `endnodes.json` |
| calib | train | `calib.npy` (uint8 NHWC RGB, letterboxed), `valset.json` |
| parse | dfc | `parsed.har`, `layers.json` (ONNX node -> HN layer map) |
| optimize | dfc | `model.alls`, `nms.json`, `optimized.har` (quantized) |
| eval | dfc | `eval_report.json` (float HAR vs INT8 HAR, same host post-processing) |
| compile | dfc | `<name>.hef`, `compiled.har` (for `hailo profiler`) |
| bundle | dfc | `deploy/` (HEF, `meta.json`, `infer_hailo.py`, `post.py`, `common.py`) |

"haf" in your request = **HAR** (Hailo Archive). `parsed.har` is the float graph, `optimized.har` the quantized one, `compiled.har` the compiled one.

## Source layout

```
src/yolo2hef_segment/
  cli.py          stage registry, run / doctor / synth
  config.py       defaults, validation
  devices.py      device -> DFC generation matrix, version checks
  train.py        Ultralytics train + float evaluation
  prune.py        structured pruning (Torch-Pruning) + fine-tune
  onnx_tools.py   export, graph audit, end-node discovery
  calib.py        calibration / validation sets (no Ultralytics needed)
  dfc.py          parse, model script, NMS JSON, optimize, emulator eval, compile, bundle
  post.py         numpy decode, NMS, mask assembly, NMS-buffer parser (shared with the Pi runtime)
  metrics.py      box / mask mAP
  synthetic.py    synthetic shapes dataset
  deploy/         Raspberry Pi runtime, setup and check scripts (copied into <workdir>/deploy)
```
