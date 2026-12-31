"""Compare matching-spec correctness records; never infer performance from wall time."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys


CONFIG = ("operator", "category", "input_shapes", "dtypes", "parameters")
PENDING = {"missing", "pending", "running", "interrupted"}
FAILED = {"config_mismatch", "output_signature_mismatch", "correctness_failed",
          "import_error", "compile_error", "runtime_error", "reference_error",
          "oom", "timeout", "worker_crash"}
STATUSES = PENDING | FAILED | {"passed", "passed_config_unverified"}
DIFFERENCES = ("torch", "triton", "numpy", "cuda_runtime", "python", "gpu", "driver",
               "hardware", "triton_target",
               "runner_sha256", "requirements_sha256",
               "seed", "timeout_seconds", "compilation_environment", "case_ids")


def required(mapping, name, context):
    value = mapping.get(name)
    if (value is None or value == [] or isinstance(value, str)
            and value.strip().lower() in {"", "unknown", "unavailable"}):
        raise ValueError(f"Missing {context}.{name}")
    return value


def load_run(path):
    path = Path(path).resolve()
    metadata = json.loads((path / "run_metadata.json").read_text())
    fingerprint = required(metadata, "fingerprint", str(path))
    for name in ("plan_sha256", "source_sha256", "input_checks_sha256", "repositories", "case_ids"):
        required(fingerprint, name, "fingerprint")
    ids = fingerprint["case_ids"]
    if not isinstance(ids, list) or len(set(ids)) != len(ids):
        raise ValueError(f"Invalid or duplicate planned case_ids in {path}")
    for repo in ("ntops_lab", "ninetoothed"):
        info = required(fingerprint["repositories"], repo, "repositories")
        required(info, "commit", repo)
        if info.get("clean") is not True:
            raise ValueError(f"Unverified source tree: {path}: {repo}")
    with (path / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        needed = {"case_id", "status", "configuration_status", "spec_check_passed", *CONFIG}
        if not needed <= set(reader.fieldnames or ()):
            raise ValueError(f"Missing result columns in {path}")
        records = {}
        for row in reader:
            case_id = row["case_id"]
            if case_id not in ids or case_id in records:
                raise ValueError(f"Unknown or duplicate case_id {case_id!r} in {path}")
            if row["status"] not in STATUSES:
                raise ValueError(f"Unknown result status for {case_id}: {row['status']!r}")
            for name in CONFIG:
                if not row[name] or row[name].strip().lower() in {"", "unknown", "unavailable"}:
                    raise ValueError(f"Unknown configuration {case_id}.{name} in {path}")
            if row["status"] == "passed" and (
                row["configuration_status"] != "matched"
                or row["spec_check_passed"].lower() != "true"
            ):
                raise ValueError(f"Unverified passed record: {case_id} in {path}")
            records[case_id] = row
    summary = json.loads((path / "summary.json").read_text())
    if (summary.get("planned") != len(ids) or summary.get("recorded") != len(records)
            or summary.get("status_counts") != dict(Counter(r["status"] for r in records.values()))):
        raise ValueError(f"Inconsistent report snapshot in {path}; retry after its report update")
    return fingerprint, records


def compare(baseline, candidate, output):
    baseline, candidate, output = map(lambda p: Path(p).resolve(), (baseline, candidate, output))
    if any(output == root or output.is_relative_to(root) for root in (baseline, candidate)):
        raise ValueError("Comparison output must be outside both source result directories")
    base, base_rows = load_run(baseline)
    current, current_rows = load_run(candidate)
    for name in ("plan_sha256", "source_sha256", "input_checks_sha256"):
        if base[name] != current[name]:
            raise ValueError(f"Incompatible fingerprint.{name}")
    for repo in ("ntops_lab", "ninetoothed"):
        if base["repositories"][repo]["commit"] != current["repositories"][repo]["commit"]:
            raise ValueError(f"Incompatible {repo} commit")
    rows = []
    categories = defaultdict(Counter)
    category_statuses = defaultdict(lambda: {"baseline": Counter(), "candidate": Counter()})
    for case_id in sorted(set(base["case_ids"]) | set(current["case_ids"])):
        left, right = base_rows.get(case_id), current_rows.get(case_id)
        if left is None and right is None:
            raise ValueError(f"Unknown configuration for unrecorded case {case_id} in both runs")
        if left is not None and right is not None:
            for name in CONFIG:
                if left[name] != right[name]:
                    raise ValueError(f"Configuration mismatch {case_id}.{name}")
        identity = left if left is not None else right
        ls, rs = (item["status"] if item is not None else "missing" for item in (left, right))
        if ls in PENDING or rs in PENDING:
            transition = "pending"
        elif "passed_config_unverified" in (ls, rs):
            transition = "unverified"
        else:
            transition = f"{'pass' if ls == 'passed' else 'fail'}_to_{'pass' if rs == 'passed' else 'fail'}"
        row = {"case_id": case_id, **{name: identity[name] for name in CONFIG},
               "baseline_status": ls, "candidate_status": rs, "transition": transition}
        for label, item in (("baseline", left), ("candidate", right)):
            for name in ("error_type", "error", "log_file"):
                row[f"{label}_{name}"] = item.get(name, "") if item else ""
        rows.append(row)
        categories[identity["category"]][transition] += 1
        category_statuses[identity["category"]]["baseline"][ls] += 1
        category_statuses[identity["category"]]["candidate"][rs] += 1
    summary = {
        "scope": "matching-spec correctness only; no performance comparison",
        "baseline": str(baseline), "candidate": str(candidate), "planned": len(rows),
        "baseline_recorded": len(base_rows), "candidate_recorded": len(current_rows),
        "transition_counts": dict(Counter(row["transition"] for row in rows)),
        "by_category": {name: dict(counts) for name, counts in sorted(categories.items())},
        "status_by_category": {name: {side: dict(counts) for side, counts in sides.items()}
                               for name, sides in sorted(category_statuses.items())},
        "metadata_differences": {name: {"baseline": base.get(name), "candidate": current.get(name)}
                                 for name in DIFFERENCES if base.get(name) != current.get(name)},
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.baseline, args.candidate, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Comparison error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
