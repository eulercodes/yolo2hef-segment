# Setup

Automated: `./setup_env.sh --apt --dfc-wheel /path/to/hailo_dataflow_compiler-*.whl` creates `.venv-train` and `.venv-dfc`, installs everything and runs `doctor`; `run_all.sh` picks those venvs up. The DFC wheel needs a free Hailo developer-zone login and cannot be downloaded by script. On the Pi: `deploy/setup_pi.sh hailo8|hailo10h`.

## Manual

Two virtualenvs: the DFC wheel pins numpy, scipy, protobuf, onnx and TensorFlow, which fight a modern Ultralytics install. The stages only exchange files.

```bash
# training env (GPU recommended)
python3 -m venv ~/venv-train && source ~/venv-train/bin/activate
pip install -r requirements-train.txt && pip install -e ".[train]"

# dfc env: Linux x86-64, Python 3.10-3.12, 16 GB RAM minimum (32 recommended)
python3 -m venv ~/venv-dfc && source ~/venv-dfc/bin/activate
pip install hailo_dataflow_compiler-<3.34.0 or 5.5.0>-py3-none-linux_x86_64.whl
pip install -r requirements-dfc.txt && pip install --no-deps -e .
sudo apt install python3-tk graphviz libgraphviz-dev

yolo2hef-segment doctor --device hailo8l
```

## Running

```bash
TRAIN_PY=~/venv-train/bin/python DFC_PY=~/venv-dfc/bin/python ./run_all.sh config.yaml
yolo2hef-segment run -c config.yaml --env train --to calib
yolo2hef-segment run -c config.yaml --env dfc --device hailo8l
yolo2hef-segment run -c config.yaml --only compile      # any single stage is re-runnable
```

Single-env alternative: `--env all` runs everything in one interpreter (works if you accept the downgrade the DFC wheel forces).

No NVIDIA GPU is needed for compilation. Level-2 optimization uses a GPU if TensorFlow sees one; on cards TF has no kernels for, run the DFC stages with `DFC_NO_GPU=1 ./run_all.sh config.yaml`.
