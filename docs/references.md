# References

Hailo and Raspberry Pi
- Hailo Model Zoo, `docs/PUBLIC_MODELS.rst` and `docs/GETTING_STARTED.rst` (system requirements, compatibility notice), https://github.com/hailo-ai/hailo_model_zoo
- Hailo Model Zoo `hailo_model_zoo/cfg/alls/generic/yolov8*.alls` and `cfg/postprocess_config/yolov8*_nms_config.json` (reference model scripts and NMS JSON), same repo
- Hailo Dataflow Compiler User Guide (developer zone, login required): model script commands, `nms_postprocess` (cited as section 5.1.5 in Hailo forum posts), compression and optimization levels (cited as 4.3.4); section numbers shift between releases
- Ultralytics, Hailo export integration (versions, outputs, calibration, limitations), https://docs.ultralytics.com/integrations/hailo
- Raspberry Pi, AI software documentation, https://www.raspberrypi.com/documentation/computers/ai.html
- Hailo Community threads used for the troubleshooting list: end-node and NMS config errors (community.hailo.ai topics 7184, 13311, 2830), YOLOv8-seg without NMS (topic 19488), YOLOv8 retraining environment and accuracy (topic 2261), Python InferModel usage (topics 16657, 13191)

Papers
- B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018, arXiv:1712.05877, section 2 (quantization scheme)
- X. Li et al., "Generalized Focal Loss", NeurIPS 2020, arXiv:2006.04388, section 3 (general distribution for box regression; the DFL head)
- D. Bolya et al., "YOLACT: Real-time Instance Segmentation", ICCV 2019, arXiv:1904.02689, section 3 (prototypes, coefficients, mask assembly)
- G. Fang et al., "DepGraph: Towards Any Structural Pruning", CVPR 2023, arXiv:2301.12900 (the dependency-graph grouping Torch-Pruning implements)
- M. Zhu and S. Gupta, "To prune, or not to prune", arXiv:1710.01878 (why sparsity needs hardware support while channel pruning does not)