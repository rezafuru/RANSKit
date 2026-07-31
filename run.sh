#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON_BIN:-../.ranskit-venv/bin/python}
trace_path=${1:-fixtures/cloudaware-g3-mini-v1.eect}
result_path=${2:-results/baseline.json}

"$python_bin" -m ranskit check
"$python_bin" -m ranskit benchmark "$trace_path" \
  --warmup "${WARMUP:-20}" \
  --samples "${SAMPLES:-200}" \
  --out "$result_path"
