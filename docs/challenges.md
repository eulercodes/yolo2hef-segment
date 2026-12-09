# Challenges on the way

### Model family

Hailo parses plain conv graphs. YOLOv8 and YOLO11 (DFL head, `reg_max=16`) are handled here. YOLOv10, RT-DETR, YOLO-World and YOLOE are rejected by Ultralytics' own Hailo export; YOLO26 detection exports but has a different head (one-to-many/one-to-one branches, 16-bit outputs) and YOLO26 segmentation is unsupported by the Hailo export, so `config.py` refuses those names unless `allow_unverified_family: true`. On Hailo-8/8L, YOLOv8 holds INT8 accuracy better than YOLO11 (attention blocks in the backbone are quantization-sensitive): Ultralytics measured about 98% vs 96% mAP50 retention for detection and 98.0% vs 93.6% for mask mAP50 on a Hailo-8L.

### Fixed input

A HEF has one static shape, batch 1. Train at the final `imgsz` (square, multiple of 32), export with `dynamic=False`. The NMS JSON `image_dims` must equal `imgsz`; a mismatch gives plausible boxes in the wrong place (a known forum failure when the JSON still said 640 for a 1024 model).

### ONNX export

Opset 11 is what Hailo's retraining flow and Ultralytics' Hailo exporter use; DFC 3.x accepts newer opsets too, but 11 is the verified path. The ONNX still contains the decode and NMS tail. You do not remove it: the parser is told where to stop (end nodes). Everything *before* the end nodes must be free of `NonMaxSuppression`, `TopK`, `GatherND`, `ScatterND`, `Loop`, `If`, `NonZero`; `onnx_tools.analyze` walks the ancestor set of the end nodes and fails early if any appear.

### End nodes

The most common failure ("Failed to determine type of layer", "layer conv41 doesn't have one output layer", `NMSConfigPostprocessException`) is wrong end nodes or an NMS JSON copied from another model. `analyze` finds the final 1x1 convs of every head branch by Ultralytics node names, then validates channel counts (`4*reg_max`, `nc`, `nm`) and uses the ONNX graph output for the proto tensor. The DFC prints its own list ("these end node names should be used"); compare it against `endnodes.json` if parsing fails, or open the ONNX and the HAR side by side in Netron.

### Name mapping

ONNX node names (`/model.22/cv2.0/cv2.0.2/Conv`) are not HAR layer names (`yolo_custom/conv41`). `parse` reads `original_names` from the HN inside the HAR and writes the mapping to `layers.json`; it falls back to matching output shapes, and refuses to continue if the mapping is ambiguous (for example `nc == 64`).

### Pruning


- Unstructured (zeroed weights) does not shrink a Hailo HEF; I found no evidence the Hailo compiler exploits sparsity, so it is not offered.
- Structured channel pruning with Torch-Pruning (dependency-graph grouping, $\ell_2$ group importance) shrinks MACs and params for real. Detect/segment output convs, the DFL conv and the proto output conv are excluded so the head contract (`4*reg_max`, `nc`, `nm`) survives. Channels are rounded to multiples of `prune.round_to` (8), the usual hardware-friendly choice in the pruning literature.
- A pruned module cannot be rebuilt from the YAML, so fine-tuning uses an Ultralytics trainer with the pruned `nn.Module` injected instead of `YOLO(...).train()`.
- Hailo cycles do not scale linearly with MACs. Compile and check `hailo profiler compiled.har` before trusting a ratio.
- Tested here: no (no torch in my sandbox). Treat it as the least-verified stage. `prune.on_failure: skip` continues with the float checkpoint.

### Quantization (always INT8)

Hailo has no FP path, so "quantize if needed" is always. Normalization is baked into the HEF (`normalization([0..],[255..])`), so the HEF takes uint8 RGB and calibration data must be **0-255 RGB, letterboxed exactly like inference** (`calib.py` and the runtime share `common.letterbox`).
- Use at least 1024 in-domain images. Out-of-domain images make the level-2 fine-tune a no-op (Ultralytics measured identical accuracy with 1238 foreign images and no fine-tune).
- DFC needs the whole calibration array in RAM as float32: 1024 images at 640x640 is about 5 GB. `optimize` caps the count to 40% of free RAM.
- Knobs in `quant:`: `optimization_level` 0-4 (2 = default, equalization plus fine-tune; higher is slower and wants a GPU), `compression_level` (more 4-bit weights, smaller HEF, accuracy cost; leave 0 below about 10M params), `output_a16` (16-bit output convs, helps box regression precision, slower), `compiler_optimization_max` (better FPS, much longer compile), `extra_alls` (raw model-script lines, for example `allocator_param(width_splitter_defuse=disabled)`, which people use against "Concat ... Agent infeasible").
- Expect a few mAP points of loss. The `eval` stage measures it with the DFC emulator: float HAR vs INT8 HAR through identical host post-processing, so the delta is quantization only.

Uniform affine INT8 (the scheme the literature calls integer-arithmetic-only inference):

$$q=\operatorname{clip}\!\big(\operatorname{round}(x/s)+z,\,-128,\,127\big),\qquad \hat x=s\,(q-z)$$

Calibration picks $s,z$ per tensor (per channel for weights) from activation statistics, which is why calibration images that do not look like deployment data hurt.

### NMS: packed vs unpacked


- `packed` (detection only): `nms_postprocess(..., meta_arch=yolov8, engine=cpu)` puts decode and NMS inside the HEF's post-processing (HailoRT runs it on the *host CPU*, `engine=cpu`). Output is one tensor per frame, by class: for each class a float count followed by `count` rows of `(y_min, x_min, y_max, x_max, score)`, coordinates normalized to the letterboxed input, at most `max_per_class` (100) boxes per class. The score threshold is compiled in: detections below it never reach you and cannot be recovered later, so pick `nms.score_th` for deployment, not for mAP.
- `unpacked`: the HEF returns raw heads; decode and NMS run in `post.py`. Needed for segmentation, handy for tuning thresholds at runtime, and independent of HailoRT's NMS limits.
- The optimize stage tries three NMS variants in order (JSON with short layer names, JSON with `net/` prefixed names, then no JSON so the DFC auto-detects) because both naming styles appear across DFC versions. It only retries on NMS-related errors.

DFL box decode, used by `post.py` (Li et al., Generalized Focal Loss):

$$\ell_k=\sum_{i=0}^{R-1} i\cdot\operatorname{softmax}(p_k)_i,\quad R=16,\qquad x_1=(c_x-\ell_0)\,s,\; y_1=(c_y-\ell_1)\,s,\; x_2=(c_x+\ell_2)\,s,\; y_2=(c_y+\ell_3)\,s$$

with $(c_x,c_y)$ the cell centre (index $+0.5$) and $s$ the stride (8, 16, 32).

### Compile

`compile` can fail on resource allocation for large models or big inputs. Levers, in order: smaller model, smaller `imgsz`, `optimization_level`, `extra_alls`. The HEF size and context count appear in the log; `hailortcli parse-hef` shows them on the device.

### Runtime


- HailoRT on the Pi must match the DFC generation (`hailo-all` apt package for Hailo-8/8L, `hailo-h10-all` for Hailo-10H on Trixie). Check with `hailortcli --version` and `hailortcli fw-control identify`.
- On Raspberry Pi OS Bookworm+, pip refuses system-wide installs. Use `python3 -m venv --system-site-packages` so `hailo_platform` from apt is visible.
- `infer_hailo.py` uses the `VDevice` + `InferModel` API with the ROUND_ROBIN scheduler (without a scheduler the async API has been reported to return untouched buffers), uint8 input, float32 outputs, and buffers sized from `infer_model.output(name).shape`. "Output buffer size X is different than expected Y" means a wrong dtype or shape on the output buffer.
- NHWC everywhere; the HEF output names equal the HAR layer names recorded in `meta.json` (shape-based fallback exists).