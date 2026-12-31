#!/usr/bin/env bash
set -euo pipefail

validation_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
validation_python="${NTOPS_PYTHON:-/home/yulinlin/anaconda3/envs/ntops-dev/bin/python}"

if [[ ! -x "$validation_python" ]]; then
    printf 'Python executable not found: %s\n' "$validation_python" >&2
    exit 2
fi

exec "$validation_python" -u "$validation_dir/run_validation.py" --resume "$@"
