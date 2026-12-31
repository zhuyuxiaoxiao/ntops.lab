"""CPU/meta tests for isolation and reporting; these do not validate GPU kernels."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import run_validation as runner


METAX_SMI_OUTPUT = """Thu Dec 31 08:00:00 2026
| MX-SMI 2.3.4                       Kernel Mode Driver Version: 3.9.35           |
| MACA Version: 3.8.4.9              BIOS Version: 1.35.2.0                       |
| GPU 0 MetaX C500   Memory 100 / 65536 MiB   Load 0%   Temperature 40 C          |
"""


class HardwareTests(unittest.TestCase):
    def test_metax_prefers_mx_smi(self):
        with mock.patch.object(runner.shutil, "which", return_value="/opt/maca/bin/mx-smi") as which:
            self.assertEqual(runner.hardware_command("metax"), ["/opt/maca/bin/mx-smi"])
        which.assert_called_once_with("mx-smi")

    def test_metax_falls_back_to_mc_smi_only_when_mx_smi_is_missing(self):
        with mock.patch.object(runner.shutil, "which", side_effect=[None, "/opt/maca/bin/mc-smi"]) as which:
            self.assertEqual(runner.hardware_command("metax"), ["/opt/maca/bin/mc-smi"])
        self.assertEqual(which.call_args_list, [mock.call("mx-smi"), mock.call("mc-smi")])

    def test_missing_metax_tools_do_not_fall_back_to_nvidia(self):
        with mock.patch.object(runner.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "requires mx-smi or mc-smi"):
                runner.hardware_command("metax")

    def test_nvidia_command_keeps_original_queries(self):
        self.assertEqual(runner.hardware_command("nvidia"), [
            "nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader",
        ])
        self.assertEqual(runner.hardware_command("nvidia", full=True), ["nvidia-smi", "-q"])

    def metax_snapshot(self, output=METAX_SMI_OUTPUT, returncode=0, stderr=""):
        return {"command": ["/opt/maca/bin/mx-smi"], "returncode": returncode,
                "stdout": output, "stderr": stderr}

    def test_metax_versions_ignore_timestamp_load_and_memory(self):
        changed = METAX_SMI_OUTPUT.replace("08:00:00", "09:01:02").replace(
            "Memory 100 / 65536 MiB   Load 0%   Temperature 40 C",
            "Memory 9000 / 65536 MiB   Load 99%   Temperature 70 C",
        )
        first = runner.driver_fingerprint("metax", self.metax_snapshot())
        second = runner.driver_fingerprint("metax", self.metax_snapshot(changed))
        self.assertEqual(first, second)
        self.assertEqual(first, {"tool": "mx-smi", "versions": {
            "smi": ["2.3.4"], "kernel_mode_driver": ["3.9.35"],
            "maca": ["3.8.4.9"], "bios": ["1.35.2.0"],
        }})
        upgraded = runner.driver_fingerprint(
            "metax", self.metax_snapshot(changed.replace("3.9.35", "3.9.36")),
        )
        self.assertNotEqual(first, upgraded)

    def test_metax_version_label_and_repeated_table_header(self):
        output = "mx-smi  version: 2.3.4\n" + METAX_SMI_OUTPUT * 2
        versions = runner.driver_fingerprint("metax", self.metax_snapshot(output))["versions"]
        self.assertEqual(versions["smi"], ["2.3.4"])

    def test_tool_failure_and_unrecognized_output_are_errors(self):
        with self.assertRaisesRegex(RuntimeError, "driver offline"):
            runner.driver_fingerprint("metax", self.metax_snapshot(returncode=1, stderr="driver offline"))
        with self.assertRaisesRegex(RuntimeError, "no recognized stable version"):
            runner.driver_fingerprint("metax", self.metax_snapshot("GPU load 50%"))
        with self.assertRaisesRegex(RuntimeError, "permission denied"):
            runner.driver_fingerprint("nvidia", {
                "command": ["nvidia-smi"], "returncode": 1,
                "stdout": "", "stderr": "permission denied",
            })

    def fake_triton(self, backend):
        target = types.SimpleNamespace(backend=backend, arch=80, warp_size=64)
        return types.SimpleNamespace(
            __version__="3.6.0", runtime=types.SimpleNamespace(driver=types.SimpleNamespace(
                active=types.SimpleNamespace(get_current_target=lambda: target),
            )),
        )

    def test_metax_rejects_other_active_triton_backends(self):
        for backend in ("maca", "metax"):
            self.assertEqual(runner.metax_triton_target(self.fake_triton(backend)), {
                "backend": backend, "arch": 80, "warp_size": 64,
            })
        for backend in ("cuda", "hip", "cpu"):
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(RuntimeError, "requires a MACA Triton backend"):
                    runner.metax_triton_target(self.fake_triton(backend))

    def test_metax_preflight_failure_is_recorded_without_running_gpu_checks(self):
        with tempfile.TemporaryDirectory(prefix="validation-preflight-test-") as folder:
            root = Path(folder)
            ntops, compiler = root / "ntops.lab", root / "ninetoothed"
            torch = types.SimpleNamespace(
                __version__="2.10.0+metax3.8.4.1", version=types.SimpleNamespace(cuda=None),
                cuda=types.SimpleNamespace(
                    is_available=lambda: True, set_device=mock.Mock(),
                    get_device_properties=lambda device: types.SimpleNamespace(
                        name="MetaX C500", total_memory=64 * 1024**3, major=8, minor=0,
                    ),
                ), ones=mock.Mock(side_effect=AssertionError("GPU execution is forbidden in this test")),
            )
            modules = {
                "numpy": types.SimpleNamespace(__version__="1.26.4"), "torch": torch,
                "triton": self.fake_triton("maca"),
                "ninetoothed": types.SimpleNamespace(__file__=str(compiler / "src/ninetoothed/__init__.py")),
                "ntops_lab": types.SimpleNamespace(__file__=str(ntops / "src/ntops_lab/__init__.py")),
            }
            snapshot = self.metax_snapshot(returncode=1, stderr="driver offline")
            result_path = root / "preflight.json"
            with mock.patch.dict(sys.modules, modules):
                with mock.patch.object(runner, "hardware_snapshot", return_value=snapshot):
                    with redirect_stderr(io.StringIO()):
                        code = runner.preflight(result_path, ntops, compiler, "metax")
            result = json.loads(result_path.read_text())
            self.assertEqual(code, 2)
            self.assertFalse(result["ok"])
            self.assertIn("driver offline", result["error"])
            self.assertEqual(result["hardware_snapshot"], snapshot)
            self.assertEqual(result["triton_target"], {"backend": "maca", "arch": 80, "warp_size": 64})
            torch.ones.assert_not_called()


class WorkbookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="validation-workbook-test-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.ntops, self.compiler = self.folder / "ntops.lab", self.folder / "ninetoothed"
        manifest = self.ntops / "src/ntops_lab/operator_manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("[]\n")
        self.workbook = self.folder / "original.xlsx"
        self.workbook.write_bytes(b"original workbook contents")
        self.plan = {"source_path": str(self.folder / "old-host/missing.xlsx"),
                     "source_sha256": runner.sha256(self.workbook),
                     "manifest_sha256": runner.sha256(manifest)}

    def git_output(self, command):
        if command[-1] == "HEAD":
            head = runner.NTOPS_COMMIT if command[2] == str(self.ntops) else runner.COMPILER_COMMIT
            return {"returncode": 0, "stdout": head, "stderr": ""}
        return {"returncode": 0, "stdout": "", "stderr": ""}

    def test_workbook_override_keeps_original_plan_and_content_hash(self):
        original_plan = dict(self.plan)
        with mock.patch.object(runner, "command_output", side_effect=self.git_output):
            repositories = runner.verify_baselines(self.plan, self.ntops, self.compiler, self.workbook)
        self.assertTrue(repositories["ntops_lab"]["clean"])
        self.assertEqual(self.plan, original_plan)

    def test_workbook_override_cannot_bypass_content_hash(self):
        self.workbook.write_bytes(b"different workbook")
        with mock.patch.object(runner, "command_output", side_effect=self.git_output):
            with self.assertRaisesRegex(ValueError, "source workbook changed"):
                runner.verify_baselines(self.plan, self.ntops, self.compiler, self.workbook)

    def test_original_call_without_override_still_uses_plan_path(self):
        self.plan["source_path"] = str(self.workbook)
        with mock.patch.object(runner, "command_output", side_effect=self.git_output):
            self.assertEqual(len(runner.verify_baselines(self.plan, self.ntops, self.compiler)), 2)

    def test_workbook_override_does_not_relax_commit_check(self):
        with mock.patch.object(runner, "command_output", return_value={
            "returncode": 0, "stdout": "different-commit", "stderr": "",
        }):
            with self.assertRaisesRegex(ValueError, "specified baseline"):
                runner.verify_baselines(self.plan, self.ntops, self.compiler, self.workbook)


class WorkerControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="validation-worker-test-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.spec_path = self.folder / "fake_spec.py"
        self.spec_path.write_text("def run_pytorch(x):\n    return x\n")
        self.case = {
            "case_id": "NTOPS-0001", "operator": "fixture_add", "category": "fixture",
            "spec_module": "fixture_spec", "input_shapes": "(4,)",
            "dtypes": "float32", "parameters": "连续",
        }
        torch = self.torch

        def make_inputs(size=4, device="meta", dtype=torch.float32):
            return (torch.empty(size, device=device, dtype=dtype),)

        self.spec = types.SimpleNamespace(
            __file__=str(self.spec_path), make_inputs=make_inputs,
            run=lambda x: x + x, run_pytorch=lambda x: x + x,
        )

    def execute(self, check):
        self.spec.check = check
        path = self.folder / "result.json"
        real_import = runner.importlib.import_module

        def import_spec(name, package=None):
            return self.spec if name == self.case["spec_module"] else real_import(name, package)

        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(runner.importlib, "import_module", side_effect=import_spec))
            for name in ("set_device", "reset_peak_memory_stats", "synchronize"):
                stack.enter_context(mock.patch.object(self.torch.cuda, name, return_value=None))
            for name in ("max_memory_allocated", "max_memory_reserved"):
                stack.enter_context(mock.patch.object(self.torch.cuda, name, return_value=0))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            code = runner.worker(self.case, path, 123)
        return code, json.loads(path.read_text())

    def test_extra_regression_shape_does_not_hide_sheet_match(self):
        def check(atol=0.1, rtol=0.2):
            for size in (4, 9):
                inputs = self.spec.make_inputs(size)
                self.spec.run(*inputs)
                self.spec.run_pytorch(*inputs)

        code, result = self.execute(check)
        self.assertEqual(code, 0)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["additional_spec_cases"], 1)
        self.assertEqual(result["check_parameters"], {"atol": 0.1, "rtol": 0.2})

    def test_numeric_check_alone_cannot_pass_wrong_input_configuration(self):
        def check():
            inputs = self.spec.make_inputs(9)
            self.spec.run(*inputs)
            self.spec.run_pytorch(*inputs)

        code, result = self.execute(check)
        self.assertEqual(code, 1)
        self.assertTrue(result["spec_check_passed"])
        self.assertEqual(result["status"], "config_mismatch")

    def test_unverified_parameters_are_not_reported_as_passed(self):
        self.case["parameters"] = "连续；not_bound=7"

        def check():
            inputs = self.spec.make_inputs()
            self.spec.run(*inputs)
            self.spec.run_pytorch(*inputs)

        _, result = self.execute(check)
        self.assertEqual(result["status"], "passed_config_unverified")

    def test_output_shape_mismatch_is_recorded(self):
        self.spec.run_pytorch = lambda x: self.torch.empty(9, device="meta")

        def check():
            inputs = self.spec.make_inputs()
            self.spec.run(*inputs)
            self.spec.run_pytorch(*inputs)

        _, result = self.execute(check)
        self.assertEqual(result["status"], "output_signature_mismatch")

    def test_eye_needs_output_check_not_make_inputs_call(self):
        self.case.update(operator="eye", input_shapes="无输入张量（输出 512 × 512）",
                         parameters="连续输出，n=512")
        self.spec.run = lambda n=512, m=None: self.torch.empty((n, m or n), device="meta")
        self.spec.run_pytorch = self.spec.run

        def check():
            for n, m in ((512, None), (257, 129)):
                self.spec.run(n=n, m=m)
                self.spec.run_pytorch(n=n, m=m)

        code, result = self.execute(check)
        self.assertEqual(code, 0)
        self.assertEqual(result["input_observations"], [])
        self.assertEqual(result["configuration_status"], "matched")
        self.assertEqual(result["additional_spec_cases"], 1)

    def test_numerical_failure_is_recorded(self):
        def check():
            self.spec.make_inputs()
            raise AssertionError("reference comparison failed")

        _, result = self.execute(check)
        self.assertEqual(result["status"], "correctness_failed")

    def test_oom_is_not_recorded_as_a_numerical_failure(self):
        def run(x):
            raise RuntimeError("CUDA out of memory")

        self.spec.run = run

        def check():
            inputs = self.spec.make_inputs()
            self.spec.run(*inputs)

        _, result = self.execute(check)
        self.assertEqual(result["status"], "oom")
        self.assertEqual(result["stage"], "kernel")

    def test_mha_retains_original_primary_output_scope(self):
        self.case["operator"] = "multi_head_attention_forward"
        self.spec.run = lambda x: (x + x, None)
        self.spec.run_pytorch = lambda x: (x + x, self.torch.empty(3, device="meta"))

        def check():
            inputs = self.spec.make_inputs()
            self.spec.run(*inputs)
            self.spec.run_pytorch(*inputs)

        _, result = self.execute(check)
        self.assertEqual(result["status"], "passed")


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="validation-controller-test-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.case = {"case_id": "NTOPS-0001", "operator": "fixture", "category": "fixture"}
        self.popen = subprocess.Popen

    def fake_worker(self, mode):
        def launch(command, **kwargs):
            path = command[command.index("--result") + 1]
            code = (
                "import json,pathlib,sys,time; p=pathlib.Path(sys.argv[1]); "
                "p.write_text(json.dumps({'status':'running','stage':'kernel'})); "
            )
            if mode == "timeout":
                code += "time.sleep(60)"
            elif mode == "crash":
                code += "sys.exit(7)"
            else:
                code += "p.write_text(json.dumps({'status':'passed','spec_check_passed':True,'configuration_status':'matched'}))"
            return self.popen([sys.executable, "-c", code, path], **kwargs)
        return launch

    def execute(self, mode, timeout=5):
        with mock.patch.object(runner.subprocess, "Popen", side_effect=self.fake_worker(mode)):
            return runner.execute_case(
                self.case, self.folder / "unused-plan.json", self.folder,
                os.environ.copy(), timeout, 123,
            )

    def test_result_and_log_survive_rerun(self):
        result, interrupted = self.execute("pass")
        self.assertFalse(interrupted)
        self.assertEqual(result["status"], "passed")
        folder = self.folder / "cases/NTOPS-0001"
        (folder / "attempt-010.log").write_text("old incomplete attempt")
        result, _ = self.execute("pass")
        self.assertTrue(result["log_file"].endswith("attempt-011.log"))
        self.assertEqual((folder / "attempt-010.log").read_text(), "old incomplete attempt")

    def test_timeout_and_crash_are_not_numeric_failures(self):
        result, _ = self.execute("timeout", timeout=0.15)
        self.assertEqual(result["status"], "timeout")
        result, _ = self.execute("crash")
        self.assertEqual(result["status"], "worker_crash")
        self.assertEqual(result["exit_code"], 7)

    def test_output_directory_lock_rejects_competing_controller(self):
        first = runner.acquire_run_lock(self.folder)
        try:
            with self.assertRaisesRegex(ValueError, "Another process"):
                runner.acquire_run_lock(self.folder)
        finally:
            first.close()
        runner.acquire_run_lock(self.folder).close()

    def test_report_keeps_failure_and_unattempted_counts(self):
        self.execute("crash")
        other = {"case_id": "NTOPS-0002", "operator": "not_run"}
        summary = runner.write_reports(self.folder, [self.case, other])
        self.assertEqual(summary["recorded"], 1)
        self.assertEqual(summary["remaining"], 1)
        self.assertEqual(summary["status_counts"], {"worker_crash": 1})
        self.assertIn("worker_crash", (self.folder / "results.csv").read_text(encoding="utf-8-sig"))

    def test_environment_keeps_other_paths_but_removes_ros(self):
        with mock.patch.dict(os.environ, {"PYTHONPATH": "/opt/ros/humble/pkg:/tmp/custom",
                                          "NINETOOTHED_BACKEND": "ascendc",
                                          "TRITON_INTERPRET": "1"}):
            env = runner.build_environment(Path("/tmp/ntops"), Path("/tmp/compiler"),
                                           self.folder, "0")
        self.assertNotIn("/opt/ros/", env["PYTHONPATH"])
        self.assertIn("/tmp/custom", env["PYTHONPATH"])
        self.assertEqual(env["NINETOOTHED_BACKEND"], "triton")
        self.assertNotIn("TRITON_INTERPRET", env)

    def test_compilation_fingerprint_records_maca_settings_without_secrets(self):
        env = {"MACA_PATH": "/opt/maca", "MACA_CLANG_PATH": "/opt/maca/mxgpu_llvm/bin",
               "MACA_VISIBLE_DEVICES": "0", "MACA_API_TOKEN": "secret",
               "TRITON_CACHE_DIR": "/tmp/triton", "UNRELATED": "skip"}
        recorded = runner.compilation_environment(env)
        self.assertEqual(recorded, {key: env[key] for key in (
            "MACA_PATH", "MACA_CLANG_PATH", "MACA_VISIBLE_DEVICES", "TRITON_CACHE_DIR",
        )})

    def test_metax_resume_ignores_dynamic_smi_and_keeps_workbook_override(self):
        plan_path, output = self.folder / "plan.json", self.folder / "output"
        workbook = self.folder / "uploaded.xlsx"
        plan_path.write_text(json.dumps({
            "source_path": "/old-host/original.xlsx", "source_sha256": "original-hash",
            "cases": [self.case],
        }))
        changed_smi = METAX_SMI_OUTPUT.replace("08:00:00", "09:01:02").replace("Load 0%", "Load 99%")
        snapshots = iter((METAX_SMI_OUTPUT, changed_smi))

        def preflight(command, **kwargs):
            self.assertEqual(command[command.index("--hardware") + 1], "metax")
            raw = {"command": ["/opt/maca/bin/mx-smi"], "returncode": 0,
                   "stdout": next(snapshots), "stderr": ""}
            runner.atomic_json(command[command.index("--result") + 1], {
                "ok": True, "torch": "2.10.0+metax3.8.4.1", "triton": "3.6.0",
                "numpy": "1.26.4", "cuda_runtime": None,
                "gpu": {"name": "MetaX C500", "compute_capability": [8, 0]},
                "hardware_snapshot": raw, "driver": runner.driver_fingerprint("metax", raw),
                "triton_target": {"backend": "maca", "arch": 80, "warp_size": 64},
            })
            return types.SimpleNamespace(returncode=0)

        def execute(case, plan, destination, env, timeout, seed):
            folder = destination / "cases" / case["case_id"]
            folder.mkdir(parents=True)
            result = {**case, "status": "passed", "spec_check_passed": True,
                      "configuration_status": "matched"}
            runner.atomic_json(folder / "latest.json", result)
            return result, False

        argv = ["run_validation.py", "--plan", str(plan_path), "--output", str(output),
                "--workbook", str(workbook), "--hardware", "metax"]
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(runner.signal, "signal"))
            stack.enter_context(mock.patch.object(runner, "acquire_run_lock", return_value=None))
            verify = stack.enter_context(mock.patch.object(runner, "verify_baselines", return_value={}))
            stack.enter_context(mock.patch.object(runner.subprocess, "run", side_effect=preflight))
            stack.enter_context(mock.patch.object(runner, "command_output", return_value={
                "returncode": 0, "stdout": "torch==2.10.0+metax3.8.4.1", "stderr": "",
            }))
            worker = stack.enter_context(mock.patch.object(runner, "execute_case", side_effect=execute))
            stack.enter_context(redirect_stdout(io.StringIO()))
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(runner.main(), 0)
            first = json.loads((output / "run_metadata.json").read_text())["fingerprint"]
            with mock.patch.object(sys, "argv", argv + ["--resume"]):
                self.assertEqual(runner.main(), 0)

        second = json.loads((output / "run_metadata.json").read_text())["fingerprint"]
        self.assertEqual(first, second)
        self.assertEqual(first["hardware"], "metax")
        self.assertEqual(first["triton_target"], {"backend": "maca", "arch": 80, "warp_size": 64})
        self.assertNotIn("hardware_snapshot", first)
        self.assertEqual(json.loads((output / "hardware.json").read_text())["stdout"], METAX_SMI_OUTPUT)
        self.assertEqual(worker.call_count, 1)
        self.assertEqual(verify.call_count, 3)
        for call in verify.call_args_list:
            self.assertEqual(call.args[3], workbook.resolve())

    def test_stop_kills_descendant_even_if_leader_exits_first(self):
        child_file = self.folder / "child-pid.txt"
        child_code = "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"
        parent_code = (
            "import pathlib,subprocess,sys,time; "
            f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}]); "
            "time.sleep(0.2); pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)"
        )
        process = self.popen([sys.executable, "-c", parent_code, str(child_file)],
                             start_new_session=True)
        try:
            deadline = time.monotonic() + 5
            while not child_file.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(child_file.exists())
            child = int(child_file.read_text())
            runner.stop_process(process)
            state = Path(f"/proc/{child}/status")
            deadline = time.monotonic() + 1
            while state.exists() and time.monotonic() < deadline:
                state_line = next(line for line in state.read_text().splitlines() if line.startswith("State:"))
                if "Z" in state_line:
                    break
                time.sleep(0.02)
            if state.exists():
                state_line = next(line for line in state.read_text().splitlines() if line.startswith("State:"))
                self.assertIn("Z", state_line)
        finally:
            runner.stop_process(process)


if __name__ == "__main__":
    unittest.main()
