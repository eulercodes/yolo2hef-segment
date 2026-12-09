# Segmentation specifics

- Start from `yolov8n/s/m-seg.pt` or `yolo11n/s/m-seg.pt`. YOLO26-seg is not supported by the Hailo export and is refused by the config check.
- **No on-chip NMS.** Hailo staff state that the `yolov8*_seg` Model Zoo models have no NMS support and that post-processing must run in the host application; the zoo's compiled `yolov8m_seg` HEF shows raw output layers, while the detection HEFs show `yolov8_nms_postprocess`. `nms_postprocess(meta_arch=yolov8)` on a seg graph fails at compile time. `config.py` therefore forces `nms.mode: unpacked` for `task: segment`.
- Outputs per frame (10 tensors, NHWC): for strides 8/16/32 the box distribution (`64`), class scores (`nc`, sigmoid compiled in) and mask coefficients (`nm = 32`, raw), plus the prototype tensor `(H/4, W/4, 32)` (160x160 at 640). End nodes: 9 head convs and the proto producer (the SiLU `Mul` after `proto/cv3`, taken from the ONNX graph's second output).
- Host mask assembly (YOLACT, Bolya et al.): for each kept detection with coefficients $c\in\mathbb R^{32}$ and prototypes $P\in\mathbb R^{h\times w\times 32}$

$$M=\sigma\!\big(P\,c\big)\quad(\text{threshold at }0.5\text{, i.e. logit}>0),$$

  cropped to the box and bilinearly upsampled. This is the expensive part on a Pi: cost grows with the number of detections, so `infer_hailo.py` defaults to `--max-det 100`; lower it for speed.
- Mask quality is the most sensitive output to INT8. If mask mAP drops more than box mAP, try `quant.output_a16: true`, then more in-domain calibration images.
- `eval` reports box and mask mAP for float HAR vs INT8 HAR. Ground-truth polygons are rasterized in letterboxed space, so the numbers are for comparing float vs INT8 here, not for comparison with Ultralytics' `val` output.
