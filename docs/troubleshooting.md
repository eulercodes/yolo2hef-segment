# Troubleshooting

Entries marked (forum) come from public Hailo Community reports; the rest are derived from the pipeline's own checks. Not every row has been reproduced on hardware.

| Symptom | Likely cause | What to do |
|---|---|---|
| `Failed to determine type of layer to create` during parse (forum) | unsupported op or wrong end nodes | re-export with opset 11, compare `endnodes.json` with the DFC's "these end node names should be used" hint, inspect in Netron |
| `layer convNN doesn't have one output layer`, `NMSConfigPostprocessException` (forum) | NMS JSON names do not match the HAR | the optimize stage already retries short names, prefixed names and auto-detect; if all fail diff `nms.json` against the Model Zoo YOLOv8 JSON and check `layers.json` |
| boxes look right but are offset or scaled | `image_dims` differs from `imgsz`, or preprocessing differs | train, export and calibrate at the same `imgsz`; use `common.letterbox` |
| `Output buffer size X is different than expected Y` (forum) | wrong dtype or shape for the NMS output buffer | float32 buffer sized from `infer_model.output(name).shape` |
| big mAP drop after INT8 | too few or off-domain calibration images; attention blocks (YOLO11) | 1024+ in-domain images, `quant.output_a16: true`, prefer YOLOv8 on Hailo-8/8L, check `eval_report.json` retention |
| TensorFlow GPU errors during optimize (e.g. `CUDA_ERROR_INVALID_HANDLE`) (forum) | TF build lacks kernels for the GPU | `DFC_NO_GPU=1 ./run_all.sh config.yaml` |
| killed or out-of-memory during optimize | calibration array held in RAM as float32 | lower `quant.calib_images`; 16 GB RAM minimum for the DFC |
| `hw_arch` rejected, or DFC version error | DFC generation does not match the device | see the device matrix; `yolo2hef-segment doctor --device <device>` |
| compile fails with allocation / "Agent infeasible" errors | model or input too large for the device | smaller model or `imgsz`, lower `optimization_level`, `quant.extra_alls` such as `allocator_param(width_splitter_defuse=disabled)` |
| HEF loads but inference errors on the Pi | HailoRT version does not match the DFC that built the HEF | align `hailortcli --version` with the DFC release notes |
