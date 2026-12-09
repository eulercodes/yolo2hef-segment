# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Fixed
- Structured pruning crashed with `IndexError: index 384 is out of bounds for dimension 0 with size 256` on current torch-pruning/torch. `C2f`/`C3k2` `cv1` layers and YOLO11 attention (`C2PSA`) convs are now excluded from pruning. Pruning works for YOLOv8 and YOLO11, detect and segment, and the prune smoke test now covers all four.

## [0.1.0] - 2026-12-09

### Added
- Pipeline stages: train, eval_pt, prune, onnx, calib, parse, optimize, eval, compile, bundle.
- Device selection: hailo8, hailo8l, hailo10h, hailo15h, hailo15l, with DFC generation checks.
- ONNX end-node discovery with head validation and post-processing-op audit.
- NMS retry ladder (short names, prefixed names, auto-detect), packed and unpacked output modes.
- Emulator accuracy check (float HAR vs INT8 HAR) with built-in box/mask mAP.
- Raspberry Pi runtime bundle and setup scripts; synthetic dataset generator.
- Mock end-to-end tests, real-Ultralytics smoke tests, CI workflows.
