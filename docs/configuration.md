# Configuration reference

All keys live in one YAML file (see `config.yaml`). Command-line `--device` overrides `device`.

| Key | Default | Meaning |
|---|---|---|
| `task` | `segment` | `detect` or `segment` |
| `device` | `hailo8l` | `hailo8`, `hailo8l`, `hailo10h`, `hailo15h`, `hailo15l` |
| `name` | `yolo_seg` | network name inside the HEF; HEF file is `<name>.hef` |
| `model` | `yolov8n-seg.pt` | Ultralytics `.pt` or `.yaml` (YOLOv8 / YOLO11 only) |
| `data` | `data.yaml` | Ultralytics-format dataset file |
| `imgsz` | `640` | square, multiple of 32, fixed in the HEF |
| `workdir` | `runs/exp` | every artifact lands here |
| `allow_unverified_family` | `false` | bypass the model-name check (YOLO26 etc.; unsupported) |
| `train.*` | | epochs, batch, workers, patience, device, `extra` (passed to Ultralytics) |
| `prune.enabled` / `ratio` / `round_to` / `finetune_epochs` / `finetune_lr` / `on_failure` | off, 0.3, 8, 30, 5e-4, abort | structured channel pruning (experimental) |
| `onnx.opset` / `simplify` | 11 / true | export options |
| `nms.mode` | `unpacked` | `packed` (detection only) or `unpacked`; segmentation is always unpacked |
| `nms.score_th` / `iou_th` / `max_per_class` | 0.25 / 0.7 / 100 | compiled into the HEF when packed |
| `quant.calib_images` / `calib_seed` | 1024 / 0 | calibration set size and shuffle seed |
| `quant.calibset_size` / `finetune_dataset_size` | 256 / 1024 | model-script calibration and fine-tune sizes (clamped to the set) |
| `quant.optimization_level` / `compression_level` | 2 / 0 | DFC optimization flavor |
| `quant.finetune_epochs` / `finetune_lr` | 4 / 1e-4 | post-quantization fine-tune (level >= 2) |
| `quant.output_a16` | false | 16-bit output layers |
| `quant.compiler_optimization_max` | false | slower compile, better FPS |
| `quant.extra_alls` | `[]` | raw model-script lines appended verbatim |
| `eval.images` / `native` / `conf` / `iou` | 500 / true / 0.001 / 0.7 | emulator evaluation |
