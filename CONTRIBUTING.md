# Contributing

Thanks for helping. Issues and PRs are welcome, especially **hardware validation reports** (device, DFC and HailoRT versions, which stages passed).

## Dev setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test,dev]"
pytest -q          # unit + mock end-to-end, no Hailo software needed
ruff check .
```

The Hailo Dataflow Compiler is not required to develop most of the code: `tests/test_e2e_mock.py` drives parse, optimize, eval, compile and bundle through a stub `ClientRunner` that emits tensors encoded from synthetic ground truth. Real Ultralytics checks live in `tests/real` (`pytest -m ultralytics`, needs torch).

## Guidelines

- Keep stages independent and file-based: a stage reads artifacts from `<workdir>` and writes new ones.
- Anything that touches the DFC API must go through `dfc.py`; keep imports of `hailo_sdk_client` lazy.
- New behavior needs a test. If it can only be verified on real tooling, say so in the PR.
- Style: `ruff check .`, 120 columns, minimal comments.

## Adding a model family

1. Extend `config.FAMILY` and `onnx_tools` end-node discovery.
2. Add a synthetic ONNX fixture to `tests/helpers.py` and a case to `tests/real`.
3. Document the head contract in `docs/`.
