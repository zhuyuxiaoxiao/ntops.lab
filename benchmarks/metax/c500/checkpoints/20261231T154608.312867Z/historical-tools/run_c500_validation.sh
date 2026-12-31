#!/usr/bin/env bash
set -euo pipefail

validation_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
validation_workspace="${NTOPS_WORKSPACE:-$(dirname -- "$validation_dir")}"
validation_python="${NTOPS_PYTHON:-python}"

if ! command -v "$validation_python" >/dev/null 2>&1; then
    printf 'Python executable not found: %s\n' "$validation_python" >&2
    exit 2
fi

exec "$validation_python" -u "$validation_dir/run_validation.py" \
    --ntops "$validation_workspace/ntops.lab" \
    --compiler "$validation_workspace/ninetoothed" \
    --plan "$validation_dir/plan.json" \
    --workbook "$validation_dir/operator_test_list.xlsx" \
    --hardware metax \
    --output "$validation_workspace/results/c500-baseline" \
    --resume "$@"
