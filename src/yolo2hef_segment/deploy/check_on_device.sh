#!/usr/bin/env bash
set -euo pipefail
HEF="${1:-}"
if [[ -z "$HEF" ]]; then HEF="$(find . -maxdepth 1 -name '*.hef' | head -1)"; fi
hailortcli --version
hailortcli fw-control identify
hailortcli parse-hef "$HEF"
hailortcli benchmark "$HEF" -t 10
