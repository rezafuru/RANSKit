#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv_path=${RANSKIT_VENV:-"$repo_dir/../.ranskit-venv"}
python_bin=${PYTHON:-python3}

"$python_bin" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))' || {
  printf '%s\n' "RANSKit requires Python 3.11 or newer" >&2
  exit 2
}
"$python_bin" -m venv "$venv_path"
"$venv_path/bin/python" -m pip install --upgrade pip
"$venv_path/bin/python" -m pip install "$repo_dir"
