#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON_BIN:-../.ranskit-venv/bin/python}
result_dir=${RESULT_DIR:-results/sweep}
sample_counts=${SAMPLE_COUNTS:-"50 200"}

mkdir -p "$result_dir"
for trace_path in fixtures/*.eect; do
  trace_name=${trace_path##*/}
  trace_name=${trace_name%.eect}
  for sample_count in $sample_counts; do
    "$python_bin" -m ranskit benchmark "$trace_path" \
      --warmup "${WARMUP:-20}" \
      --samples "$sample_count" \
      --out "$result_dir/${trace_name}-${sample_count}.json"
  done
done
