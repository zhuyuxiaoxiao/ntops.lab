# RTX 5070 Ti Laptop baseline correctness

This directory publishes the local NVIDIA validation method and its historical
data for contest 1-2. All **1,124 spreadsheet-linked correctness entries passed**
and matched their declared configurations. The run did not measure steady-state
kernel latency, speedup, or competition performance scores.

The operator and compiler implementations used by that run were clean checkouts:

| Repository | Baseline commit |
|---|---|
| InfiniTensor/ntops.lab | `17b1dbd602fbbc84f35a5d37849becf6d8d72532` |
| InfiniTensor/ninetoothed | `4295e9c767805b619418f9ab8d0692f186772b1b` |

## Published contents

- `data/`: the user-supplied original workbook, unchanged normalized plan,
  configuration audit and tabular case list.
- `tools/`: a snapshot of the current validation controller, input checks,
  plan parser, comparison tool and CPU tests.
- `results/nvidia-5070ti-20261225/`: the original report, summary, CSV, hardware,
  dependency and run metadata, plus all 1,124 per-case `latest.json` records.
- `ARCHIVE_MANIFEST.json`: checksums and provenance for the copied data and
  tool snapshot. The archive validator also checks IDs, configurations and
  agreement between the plan, CSV and per-case records.

The local `.gitattributes` preserves file bytes, including the CSV line endings,
so checksum verification is not changed by Git's automatic text conversion.

Compilation caches, virtual environments, core dumps and per-attempt text logs
are excluded. Historical JSON/CSV may reference their original workstation
paths; those fields have been preserved as evidence, not rewritten as portable
paths. The original report describes logs available on that workstation.

## Historical tool version versus current tools

The original run recorded controller SHA256
`942382578fb3cbcc955fb5d1b923089c2155a81296ba4031ca66304b52e6ad50`.
The published current controller adds later MetaX and workbook-path support;
its checksum is recorded separately in `ARCHIVE_MANIFEST.json`. The original
controller bytes are not included. The original metadata and plan remain
unchanged, and input-check code still matches the recorded fingerprint.

Consequently, this package contains the recorded historical results and a
current reproduction tool, not a claim that the current controller is byte
identical to the historical one. New executions require new output directories;
do not resume into the archived result set or change its metadata.

## Verify the data without a GPU

From this repository checkout:

```bash
python benchmarks/contest_1_2/validate_archive.py
python -m unittest discover -s benchmarks/contest_1_2/tools -p 'test_*.py'
```

These checks validate archive integrity and CPU behavior only.

The archived `requirements.txt` is an environment snapshot, not a portable
installer: it contains the original workstation's editable paths. Configure
PyTorch/Triton for the selected hardware and install the two source checkouts
at their actual paths. Do not copy a virtual environment between platforms.

## Reproduce against separate baseline worktrees

The `platform/nvidia-5070ti` branch contains these added materials, so its new
HEAD is not the measured operator baseline. Keep separate clean baseline
worktrees and pass their paths explicitly. For example, with sibling clones
named `ntops.lab` and `ninetoothed`:

```bash
git -C ntops.lab worktree add --detach ../ntops-baseline \
  17b1dbd602fbbc84f35a5d37849becf6d8d72532
git -C ninetoothed worktree add --detach ../ninetoothed-baseline \
  4295e9c767805b619418f9ab8d0692f186772b1b
```

Activate the NVIDIA environment and, from the directory containing both
repository clones, first validate the plan without starting a GPU test:

```bash
python ntops.lab/benchmarks/contest_1_2/run_baseline.py \
  --ntops ntops-baseline --compiler ninetoothed-baseline \
  --output validation-results/nvidia-new-run \
  --hardware nvidia --plan-only --operators add,mm,eye
```

Use the same explicit paths with `--preflight-only` to inspect GPU access.
For a small GPU run, remove `--plan-only` and keep `--operators add,mm,eye`.
For the full 1,124-entry run, omit the operator filter. Use `--resume` only for
the newly created output directory with an unchanged run fingerprint.

`run_baseline.py` fixes the bundled plan/workbook locations and requires explicit
repository and output paths. The underlying controller still enforces both
baseline commits and clean source worktrees. Its 300-second per-case watchdog
includes imports and compilation and is a development setting, not an official
contest timeout.

The copied `run_5070_validation.sh` retains a workstation-specific interpreter
default and is included as a reference; use the Python entry point above on
other machines. Direct calls to copied tools should also pass explicit paths.

## Other platforms

The current controller has a `--hardware metax` mode for a matching MetaX
environment. The NVIDIA archive is not evidence of MetaX correctness. New
MetaX runs need their own environment checks, output directory and hardware
records. This controller does not provide the Ascend NPU validation adapter.

The observed C500 seven-operator smoke checks and Ascend debugging are separate
platform checkpoints. Follow the source synchronization instructions in
`docs/platform-sync.md` before switching worktrees or editable imports.
