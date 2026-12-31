# Validation of this publication

The following publication checks completed locally. They do not rerun GPU
kernels or add new performance results to the historical NVIDIA record.

- Archive verification: all copied checksums, original workbook and plan,
  dependency fingerprint, CSV, summary and 1,124 structured records agree.
- Negative archive check: an altered summary file is rejected.
- Plan regeneration: the bundled workbook reproduces the original source and
  manifest hashes, all 1,124 case configurations and the audit summary.
- Current tool CPU tests: **48 tests passed** with unittest discovery.
- Portable entry point: plan-only selection of `add,mm,eye` passed against the
  two clean, pinned baseline worktrees with the bundled workbook override.

The historical run itself was executed on the user's NVIDIA host. Its recorded
controller fingerprint is retained unchanged. The later controller snapshot
published here differs from that historical controller and is identified in
`ARCHIVE_MANIFEST.json`. The historical controller bytes are not included.

GPU execution, latency benchmarking, Ascend adaptation and full MetaX validation
were not performed by these publication checks.
