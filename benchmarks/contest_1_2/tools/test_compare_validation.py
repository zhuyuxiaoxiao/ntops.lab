"""CPU fixtures for cross-device correctness comparisons."""

from collections import Counter
import csv
import json
from pathlib import Path
import tempfile
import unittest

import compare_validation as comparison


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base, self.candidate = self.root / "base", self.root / "candidate"
        self.output = self.root / "comparison"

    def fixture(self, path, states, ids=None, changes=None):
        path.mkdir(exist_ok=True)
        fingerprint = {"plan_sha256": "plan", "source_sha256": "workbook", "input_checks_sha256": "checks",
                       "case_ids": ids or list(states), "torch": "baseline-torch",
                       "repositories": {name: {"commit": name + "-commit", "clean": True}
                                        for name in ("ntops_lab", "ninetoothed")}}
        fingerprint.update(changes or {})
        (path / "run_metadata.json").write_text(json.dumps({"fingerprint": fingerprint}))
        rows = [{"case_id": key, "operator": key + "_op", "category": "pointwise",
                 "input_shapes": "(4,)", "dtypes": "float32", "parameters": "continuous",
                 "status": status, "configuration_status": "matched" if status == "passed" else "not_observed",
                 "spec_check_passed": status == "passed"} for key, status in states.items()]
        with (path / "results.csv").open("w", newline="") as stream:
            fields = ["case_id", *comparison.CONFIG, "status", "configuration_status", "spec_check_passed"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        (path / "summary.json").write_text(json.dumps({
            "planned": len(fingerprint["case_ids"]), "recorded": len(rows),
            "status_counts": dict(Counter(states.values())),
        }))

    def run_compare(self):
        return comparison.compare(self.base, self.candidate, self.output)

    def test_transitions_and_missing_pending_are_separate(self):
        self.fixture(self.base, {"1": "passed", "2": "passed", "3": "runtime_error", "4": "passed"})
        self.fixture(self.candidate, {"1": "passed", "2": "compile_error", "3": "passed"},
                     ids=["1", "2", "3", "4"], changes={"torch": "vendor-torch", "runner_sha256": "new"})
        result = self.run_compare()
        self.assertEqual(result["transition_counts"], {
            "pass_to_pass": 1, "pass_to_fail": 1, "fail_to_pass": 1, "pending": 1})
        self.assertEqual(result["by_category"]["pointwise"], result["transition_counts"])
        self.assertIn("torch", result["metadata_differences"])
        with (self.output / "comparison.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[-1]["candidate_status"], "missing")
        self.assertFalse(any("wall" in key or "speed" in key for key in rows[0]))

    def test_interrupted_and_unverified_are_not_failed(self):
        self.fixture(self.base, {"1": "passed", "2": "passed"})
        self.fixture(self.candidate, {"1": "interrupted", "2": "passed_config_unverified"})
        self.assertEqual(self.run_compare()["transition_counts"], {"pending": 1, "unverified": 1})

    def test_mismatched_source_identity_is_rejected_before_output(self):
        self.fixture(self.base, {"1": "passed"})
        for key in ("plan_sha256", "source_sha256", "input_checks_sha256", "repositories"):
            with self.subTest(key=key):
                value = {"ntops_lab": {"commit": "other", "clean": True},
                         "ninetoothed": {"commit": "ninetoothed-commit", "clean": True}} if key == "repositories" else "other"
                self.fixture(self.candidate, {"1": "passed"}, changes={key: value})
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    self.run_compare()
                self.assertFalse(self.output.exists())

    def test_mismatched_or_unknown_configuration_is_rejected(self):
        self.fixture(self.base, {"1": "passed"})
        for replacement in ("(8,)", "unknown", ""):
            with self.subTest(replacement=replacement):
                self.fixture(self.candidate, {"1": "passed"})
                path = self.candidate / "results.csv"
                path.write_text(path.read_text().replace('"(4,)"', json.dumps(replacement)))
                with self.assertRaisesRegex(ValueError, "configuration|Configuration"):
                    self.run_compare()

    def test_refuses_to_overwrite_source_results(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            comparison.compare(self.base, self.candidate, self.base)

    def test_empty_candidate_is_all_pending(self):
        self.fixture(self.base, {"1": "passed", "2": "passed"})
        self.fixture(self.candidate, {}, ids=["1", "2"])
        self.assertEqual(self.run_compare()["transition_counts"], {"pending": 2})

    def test_unknown_planned_configuration_is_rejected(self):
        self.fixture(self.base, {"1": "passed"}, ids=["1", "2"])
        self.fixture(self.candidate, {"1": "passed"}, ids=["1", "2"])
        with self.assertRaisesRegex(ValueError, "Unknown configuration"):
            self.run_compare()

    def test_inconsistent_snapshot_is_rejected(self):
        self.fixture(self.base, {"1": "passed"})
        self.fixture(self.candidate, {"1": "passed"})
        (self.candidate / "summary.json").write_text('{"planned": 1, "recorded": 0}')
        with self.assertRaisesRegex(ValueError, "Inconsistent report snapshot"):
            self.run_compare()


if __name__ == "__main__":
    unittest.main()
