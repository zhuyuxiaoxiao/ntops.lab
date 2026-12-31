"""Check the published historical NVIDIA data without importing a GPU framework."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root):
    manifest = json.loads((root / "ARCHIVE_MANIFEST.json").read_text())
    for name, expected in manifest["files"].items():
        path = root / name
        if not path.is_file() or digest(path) != expected["sha256"]:
            raise ValueError(f"Missing or changed archive file: {name}")
    plan = json.loads((root / "data/plan.json").read_text())
    archive = root / "results/nvidia-5070ti-20261225"
    metadata = json.loads((archive / "run_metadata.json").read_text())
    summary = json.loads((archive / "summary.json").read_text())
    fingerprint = metadata["fingerprint"]
    if digest(root / "data/plan.json") != fingerprint["plan_sha256"]:
        raise ValueError("Historical plan fingerprint does not match")
    if digest(root / "data/operator_cases.xlsx") != fingerprint["source_sha256"]:
        raise ValueError("Original workbook fingerprint does not match")
    # command_output stripped pip's stdout before hashing; the saved file adds
    # a newline. The manifest above still checks the complete file bytes.
    requirements = (archive / "requirements.txt").read_text().strip().encode()
    if hashlib.sha256(requirements).hexdigest() != fingerprint["requirements_sha256"]:
        raise ValueError("Historical dependency snapshot fingerprint does not match")
    expected = {case["case_id"]: case for case in plan["cases"]}
    if len(expected) != 1124 or len(plan["cases"]) != len(expected):
        raise ValueError("Expected 1124 unique planned cases")
    with (archive / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["case_id"]: row for row in rows}
    if len(rows) != len(expected) or set(by_id) != set(expected):
        raise ValueError("CSV does not cover the planned case IDs exactly once")
    records = list((archive / "cases").glob("*/latest.json"))
    if {path.parent.name for path in records} != set(expected) or len(records) != len(expected):
        raise ValueError("Structured records do not cover the planned case IDs")
    fields = ("operator", "category", "input_shapes", "dtypes", "parameters", "validation_url")
    for path in records:
        item = json.loads(path.read_text())
        case_id = path.parent.name
        if item["case_id"] != case_id:
            raise ValueError(f"Record ID mismatch: {case_id}")
        if not (item["status"] == "passed" and item["spec_check_passed"] is True
                and item["configuration_status"] == "matched" and item["exit_code"] == 0):
            raise ValueError(f"Record does not support the reported pass: {case_id}")
        if by_id[case_id]["status"] != "passed":
            raise ValueError(f"CSV pass status mismatch: {case_id}")
        for field in fields:
            if item[field] != expected[case_id][field] or by_id[case_id][field] != expected[case_id][field]:
                raise ValueError(f"Configuration mismatch: {case_id} {field}")
    if summary["status_counts"] != {"passed": 1124} or summary["remaining"] != 0:
        raise ValueError("Summary disagrees with the archived records")
    print("PASS: archive checksums, workbook, plan, CSV and 1124 correctness records agree")
    print("Scope: archived correctness evidence; no GPU execution or latency measurement performed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        validate(args.root.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Archive validation failed: {error}\n")


if __name__ == "__main__":
    main()
