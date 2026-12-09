# Security policy

Report vulnerabilities privately via GitHub's "Report a vulnerability" (Security tab), not in public issues.

Scope: this repository's Python code and scripts. Vulnerabilities in the Hailo Dataflow Compiler, HailoRT or Ultralytics belong to their vendors.

Notes for users: `torch.load`-style loading of `.pt` checkpoints executes pickled code. Only load checkpoints you trust. The pipeline never downloads or executes anything other than through `pip`, Ultralytics' own weight download and the Hailo toolchain you install yourself.
