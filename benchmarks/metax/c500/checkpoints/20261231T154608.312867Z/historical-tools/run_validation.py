"""Run the spreadsheet-linked baseline validators in isolated CUDA processes.

This records correctness and input conformance. Process wall time is never
reported as steady-state operator latency or a competition performance score.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
NTOPS_COMMIT = "17b1dbd602fbbc84f35a5d37849becf6d8d72532"
COMPILER_COMMIT = "4295e9c767805b619418f9ab8d0692f186772b1b"
CSV_FIELDS = (
    "case_id", "operator", "category", "status", "configuration_status",
    "spec_check_passed", "stage", "wall_seconds", "peak_allocated_bytes",
    "peak_reserved_bytes", "host_peak_rss_bytes", "error_type", "error",
    "input_shapes", "dtypes", "parameters", "validation_url", "log_file",
)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def acquire_run_lock(output):
    lock = (output / ".run.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ValueError("Another process is using this output directory") from None
    lock.seek(0)
    lock.truncate()
    lock.write(f"pid={os.getpid()}\n")
    lock.flush()
    return lock


def command_output(command, *, env=None, timeout=30):
    result = subprocess.run(
        command, capture_output=True, text=True, env=env, timeout=timeout
    )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout.strip(), "stderr": result.stderr.strip(),
    }


def hardware_command(hardware, *, full=False):
    if hardware == "nvidia":
        if full:
            return ["nvidia-smi", "-q"]
        return ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"]
    if hardware != "metax":
        raise ValueError(f"Unknown hardware vendor: {hardware}")
    executable = shutil.which("mx-smi") or shutil.which("mc-smi")
    if executable is None:
        raise RuntimeError("MetaX hardware requires mx-smi or mc-smi on PATH")
    return [executable]


def hardware_snapshot(hardware, *, full=False, env=None):
    command = hardware_command(hardware, full=full)
    return {"command": command, **command_output(command, env=env, timeout=10)}


def driver_fingerprint(hardware, snapshot):
    if snapshot["returncode"]:
        detail = snapshot["stderr"] or snapshot["stdout"]
        raise RuntimeError(f"{snapshot['command'][0]} failed: {detail}")
    if hardware == "nvidia":
        return {key: snapshot[key] for key in ("returncode", "stdout", "stderr")}
    # Full MetaX SMI tables include timestamps, temperatures, memory use and load.
    # Only labelled versions belong in the resume fingerprint.
    text = snapshot["stdout"]
    labels = {
        "smi": r"(?:MX|MC)-SMI(?:\s+version)?",
        "kernel_mode_driver": r"Kernel\s+Mode\s+Driver\s+Version",
        "maca": r"MACA\s+Version",
        "bios": r"BIOS\s+Version",
    }
    versions = {}
    for name, label in labels.items():
        values = re.findall(
            rf"\b{label}\s*:?\s*([vV]?[0-9][A-Za-z0-9_.+/-]*)", text,
            flags=re.IGNORECASE,
        )
        if values:
            versions[name] = sorted(set(values))
    if not versions:
        raise RuntimeError("MetaX SMI output contains no recognized stable version information")
    return {"tool": Path(snapshot["command"][0]).name, "versions": versions}


def metax_triton_target(triton):
    target = triton.runtime.driver.active.get_current_target()
    backend = str(target.backend).lower()
    if backend not in {"maca", "metax"}:
        raise RuntimeError(f"MetaX validation requires a MACA Triton backend; active backend is {backend!r}")
    return {"backend": backend, "arch": target.arch, "warp_size": int(target.warp_size)}


def build_environment(ntops, compiler, output, visible_devices):
    env = os.environ.copy()
    paths = [str(compiler / "src"), str(ntops / "src")]
    paths += [
        item for item in env.get("PYTHONPATH", "").split(os.pathsep)
        if item and "/opt/ros/" not in item
    ]
    env.update({
        "PYTHONPATH": os.pathsep.join(dict.fromkeys(paths)),
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1", "NTOPS_RUN_OPERATOR_VALIDATION": "1",
        "CUDA_VISIBLE_DEVICES": visible_devices,
        "NINETOOTHED_BACKEND": "triton", "NINETOOTHED_PLATFORM": "generic",
        "NINETOOTHED_CACHE_DIR": str(output / "cache" / "ninetoothed"),
        "TRITON_CACHE_DIR": str(output / "cache" / "triton"),
    })
    # A previous NPU or interpreter session must not silently alter this baseline.
    for name in (
        "NINETOOTHED_COMPUTE_ARCH", "TRITON_INTERPRET", "TRITON_ALWAYS_COMPILE",
    ):
        env.pop(name, None)
    return env


def compilation_environment(env):
    explicit = {"CC", "CXX", "CUDA_HOME", "CUDA_PATH", "TORCH_CUDA_ARCH_LIST",
                "LD_LIBRARY_PATH", "PATH", "CUDA_VISIBLE_DEVICES",
                "MACA_PATH", "MACA_CLANG_PATH"}
    return {
        key: value for key, value in sorted(env.items())
        if (key in explicit or key.startswith(("NINETOOTHED_", "TRITON_", "MACA_")))
        and not any(part in key.upper() for part in ("TOKEN", "PASSWORD", "SECRET", "API_KEY"))
    }


def verify_baselines(plan, ntops, compiler, workbook=None):
    result = {}
    for label, path, expected in (
        ("ntops_lab", ntops, NTOPS_COMMIT),
        ("ninetoothed", compiler, COMPILER_COMMIT),
    ):
        head = command_output(["git", "-C", str(path), "rev-parse", "HEAD"])
        dirty = command_output(["git", "-C", str(path), "status", "--porcelain"])
        if head["returncode"] or head["stdout"] != expected:
            raise ValueError(f"{label} must be at the specified baseline {expected}")
        if dirty["returncode"] or dirty["stdout"]:
            raise ValueError(f"{label} worktree is not clean; baseline results would be ambiguous")
        result[label] = {"path": str(path), "commit": expected, "clean": True}
    manifest = ntops / "src/ntops_lab/operator_manifest.json"
    if sha256(manifest) != plan["manifest_sha256"]:
        raise ValueError("The manifest differs from the spreadsheet audit")
    if sha256(workbook if workbook is not None else plan["source_path"]) != plan["source_sha256"]:
        raise ValueError("The source workbook changed; regenerate the plan before testing")
    return result


def tensor_signature(value, torch):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (tuple, list)):
        return [tensor_signature(item, torch) for item in value]
    if isinstance(value, dict):
        return {str(key): tensor_signature(item, torch) for key, item in value.items()}
    return {"python_type": type(value).__name__}


def preflight(path, ntops, compiler, hardware="nvidia"):
    result = {"time": timestamp(), "ok": False, "python": sys.executable,
              "hardware": hardware}
    try:
        import numpy
        import torch
        import triton
        import ninetoothed
        import ntops_lab

        result.update({
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "triton": triton.__version__, "numpy": numpy.__version__,
            "ninetoothed_file": ninetoothed.__file__,
            "ntops_lab_file": ntops_lab.__file__,
            "cuda_available": torch.cuda.is_available(),
        })
        for root, actual in (
            (ntops, ntops_lab.__file__), (compiler, ninetoothed.__file__),
        ):
            if not Path(actual).resolve().is_relative_to(root.resolve()):
                raise RuntimeError(f"Imported code is outside the intended checkout: {actual}")
        if not result["cuda_available"]:
            raise RuntimeError(
                "This process cannot access CUDA. Run this command in the host terminal "
                "where the PyTorch GPU smoke test passed."
            )
        torch.cuda.set_device(0)
        props = torch.cuda.get_device_properties(0)
        result["gpu"] = {
            "name": props.name, "total_memory_bytes": props.total_memory,
            "compute_capability": [props.major, props.minor],
            "uuid": str(getattr(props, "uuid", "unavailable")),
        }
        if hardware == "metax":
            result["triton_target"] = metax_triton_target(triton)
        result["hardware_snapshot"] = hardware_snapshot(hardware)
        result["driver"] = driver_fingerprint(hardware, result["hardware_snapshot"])
        x = torch.ones(16, device="cuda")
        torch.testing.assert_close((x + x).cpu(), torch.full((16,), 2.0))
        torch.cuda.synchronize()
        result["ok"] = True
    except Exception as error:
        result.update(error_type=type(error).__name__, error=str(error))
        traceback.print_exc()
    atomic_json(path, result)
    return 0 if result["ok"] else 2


def classify_error(error, stage):
    text = (type(error).__name__ + " " + str(error)).lower()
    if "out of memory" in text or "outofmemory" in text:
        return "oom"
    if any(word in text for word in (
        "compilationerror", "compiletimeassert", "ptxas", "llvm error",
    )):
        return "compile_error"
    if stage == "reference":
        return "reference_error"
    if isinstance(error, AssertionError):
        return "correctness_failed"
    if stage == "import_spec":
        return "import_error"
    return "runtime_error"


def worker(case, result_path, seed):
    result = {
        **case, "status": "running", "stage": "initialize", "started_at": timestamp(),
        "spec_check_passed": False, "configuration_status": "not_observed",
        "input_observations": [], "creation_observations": [], "output_observations": [],
        "correctness_basis": "spreadsheet-linked baseline spec.check()",
        "timing_scope": "process/check wall time only; not operator latency",
        "worker_pid": os.getpid(), "process_group": os.getpgrp(),
    }
    print(f"Worker pid={os.getpid()} process_group={os.getpgrp()}", flush=True)
    started = time.monotonic()

    def stage(name):
        result["stage"] = name
        atomic_json(result_path, result)

    try:
        import numpy
        import torch
        from input_checks import validate_inputs, validate_output

        torch.cuda.set_device(0)
        random.seed(seed)
        numpy.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        stage("import_spec")
        spec = importlib.import_module(case["spec_module"])
        result["spec_path"] = spec.__file__
        result["spec_sha256"] = sha256(spec.__file__)
        signature = inspect.signature(spec.check)
        result["check_parameters"] = {
            key: parameter.default for key, parameter in signature.parameters.items()
            if parameter.default is not inspect.Parameter.empty
            and isinstance(parameter.default, (bool, int, float, str, type(None)))
        }
        original_inputs = spec.make_inputs
        inputs_signature = inspect.signature(original_inputs)

        def observed_inputs(*args, **kwargs):
            stage("generate_inputs")
            bound = inputs_signature.bind(*args, **kwargs)
            bound.apply_defaults()
            inputs = original_inputs(*args, **kwargs)
            observed = validate_inputs(
                case, inputs, make_inputs_kwargs=dict(bound.arguments), spec_path=spec.__file__,
            )
            result["input_observations"].append(observed)
            stage("check")
            return inputs

        spec.make_inputs = observed_inputs
        for name, observed_stage, output_kind in (
            ("run", "kernel", "actual"), ("run_pytorch", "reference", "expected"),
        ):
            original = getattr(spec, name)

            def observed_run(*args, _original=original, _stage=observed_stage,
                             _kind=output_kind, **kwargs):
                stage(_stage)
                output = _original(*args, **kwargs)
                result["output_observations"].append({
                    "kind": _kind, "signature": tensor_signature(output, torch),
                })
                if _kind == "actual":
                    creation = validate_output(case, output)
                    if creation["status"] != "not_specified":
                        result["creation_observations"].append(creation)
                stage("check")
                return output

            setattr(spec, name, observed_run)

        stage("check")
        spec.check()
        torch.cuda.synchronize()
        result["spec_check_passed"] = True
        observations = result["input_observations"] + result["creation_observations"]
        matched = [item for item in observations if item["status"] == "matched"]
        if matched:
            result["configuration_status"] = "matched"
            result["status"] = "passed"
        elif any(item["status"] == "unverified" for item in observations):
            result["configuration_status"] = "unverified"
            result["status"] = "passed_config_unverified"
        else:
            result["configuration_status"] = "mismatch" if observations else "not_observed"
            result["status"] = "config_mismatch"
        actual = [item["signature"] for item in result["output_observations"] if item["kind"] == "actual"]
        expected = [item["signature"] for item in result["output_observations"] if item["kind"] == "expected"]
        if case["operator"] == "multi_head_attention_forward":
            # The linked check explicitly unpacks and validates only output[0].
            actual = [item[0] for item in actual]
            expected = [item[0] for item in expected]
            result["output_signature_scope"] = "first output, as in the linked validator"
        if actual and expected and actual != expected:
            result.update(status="output_signature_mismatch", error_type="OutputSignatureMismatch",
                          error="Output shape/dtype or Python structure differs from the reference")
        result["additional_spec_cases"] = max(0, len(observations) - len(matched))
        result["stage"] = "completed"
    except Exception as error:
        result.update(
            status=classify_error(error, result["stage"]),
            error_type=type(error).__name__, error=str(error),
        )
        traceback.print_exc()
    finally:
        if "torch" in locals():
            try:
                result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            except Exception:
                pass
        result["host_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        result["wall_seconds"] = time.monotonic() - started
        result["finished_at"] = timestamp()
        atomic_json(result_path, result)
    return 0 if result["status"] == "passed" else 1


def stop_process(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    # A compiler child may outlive a worker that already exited on SIGTERM.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def execute_case(case, plan_path, output, env, timeout, seed):
    folder = output / "cases" / case["case_id"]
    folder.mkdir(parents=True, exist_ok=True)
    previous_attempts = [
        int(match.group(1)) for path in folder.glob("attempt-*")
        if (match := re.match(r"attempt-(\d+)\.", path.name))
    ]
    attempt = 1 + max(previous_attempts, default=0)
    result_path = folder / f"attempt-{attempt:03d}.json"
    log_path = folder / f"attempt-{attempt:03d}.log"
    command = [
        sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
        "--plan", str(plan_path), "--case-id", case["case_id"],
        "--result", str(result_path), "--seed", str(seed),
    ]
    started = time.monotonic()
    status_override = None
    interrupted = False
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env,
            start_new_session=True,
        )
        try:
            next_heartbeat = 30
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed >= timeout:
                    status_override = "timeout"
                    stop_process(process)
                    break
                try:
                    process.wait(timeout=min(5, timeout - elapsed))
                except subprocess.TimeoutExpired:
                    if time.monotonic() - started >= next_heartbeat:
                        print(f"  {case['case_id']} still running ({int(time.monotonic() - started)}s)", flush=True)
                        next_heartbeat += 30
        except KeyboardInterrupt:
            interrupted = True
            status_override = "interrupted"
            stop_process(process)
    result = json.loads(result_path.read_text()) if result_path.exists() else dict(case)
    if status_override:
        result.update(status=status_override, error_type=status_override,
                      error=f"Worker {status_override}; per-case limit {timeout}s")
    elif result.get("status") in (None, "running"):
        result.update(status="worker_crash", error_type="WorkerExit",
                      error=f"Worker exited with code {process.returncode} before completing")
    result.update(
        case_id=case["case_id"], operator=case["operator"], category=case["category"],
        log_file=str(log_path), exit_code=process.returncode,
        process_wall_seconds=time.monotonic() - started, timeout_seconds=timeout,
    )
    atomic_json(result_path, result)
    atomic_json(folder / "latest.json", result)
    return result, interrupted


def write_reports(output, cases):
    results = []
    for case in cases:
        path = output / "cases" / case["case_id"] / "latest.json"
        if path.exists():
            results.append(json.loads(path.read_text()))
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    counts = dict(sorted(Counter(item["status"] for item in results).items()))
    summary = {
        "updated_at": timestamp(), "scope": "linked-spec correctness; no latency measurements",
        "planned": len(cases), "recorded": len(results),
        "remaining": len(cases) - sum(item["status"] != "interrupted" for item in results),
        "status_counts": counts,
        "numeric_check_passed": sum(item.get("spec_check_passed") is True for item in results),
        "configuration_matched": sum(item.get("configuration_status") == "matched" for item in results),
        "memory_scope": "PyTorch allocator peaks, not total device memory consumption",
    }
    atomic_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=HERE / "plan.json")
    parser.add_argument("--ntops", type=Path, default=WORKSPACE / "ntops.lab")
    parser.add_argument("--compiler", type=Path, default=WORKSPACE / "ninetoothed")
    parser.add_argument("--workbook", type=Path,
                        help="Read the original workbook here without changing the plan or its expected hash")
    parser.add_argument("--hardware", choices=("nvidia", "metax"), default="nvidia")
    parser.add_argument("--output", type=Path, default=HERE / "results/rtx5070ti-baseline")
    parser.add_argument("--operators", help="Comma-separated exact operator names")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--seed", type=int, default=20260917)
    parser.add_argument("--visible-devices", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--preflight-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case-id", help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.preflight_worker:
        return preflight(args.result, args.ntops, args.compiler, args.hardware)
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    if args.worker:
        case = next(item for item in plan["cases"] if item["case_id"] == args.case_id)
        return worker(case, args.result, args.seed)

    def request_stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGHUP, request_stop)
    if args.timeout <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("timeout and limit must be positive")
    args.ntops, args.compiler = args.ntops.resolve(), args.compiler.resolve()
    if args.workbook is not None:
        args.workbook = args.workbook.resolve()
    repos = verify_baselines(plan, args.ntops, args.compiler, args.workbook)
    cases = plan["cases"]
    if args.operators:
        requested = set(args.operators.split(","))
        missing = requested - {case["operator"] for case in cases}
        if missing:
            parser.error(f"Unknown operators: {sorted(missing)}")
        cases = [case for case in cases if case["operator"] in requested]
    if args.limit:
        cases = cases[:args.limit]
    print(f"Plan verified: {len(plan['cases'])} cases; selected {len(cases)}. Both baseline worktrees clean.", flush=True)
    if args.plan_only:
        print(json.dumps({"selected_ids": [case["case_id"] for case in cases], "repositories": repos}, ensure_ascii=False, indent=2))
        return 0
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_lock = acquire_run_lock(output)
    metadata_path = output / "run_metadata.json"
    if metadata_path.exists() and not args.resume and not args.preflight_only:
        parser.error("Output already contains a run. Use --resume or choose a new --output.")
    env = build_environment(args.ntops, args.compiler, output, args.visible_devices)
    preflight_folder = output / "preflights"
    preflight_folder.mkdir(exist_ok=True)
    preflight_path = preflight_folder / f"{time.time_ns()}-{os.getpid()}.json"
    preflight_log = preflight_path.with_suffix(".log")
    with preflight_log.open("w") as log:
        checked = subprocess.run([
            sys.executable, str(Path(__file__).resolve()), "--preflight-worker",
            "--result", str(preflight_path), "--ntops", str(args.ntops),
            "--compiler", str(args.compiler),
            "--hardware", args.hardware,
        ], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=60)
    pre = json.loads(preflight_path.read_text())
    if checked.returncode or not pre.get("ok"):
        print(f"GPU preflight failed: {pre.get('error')}. See {preflight_log}", flush=True)
        return 2
    print(f"GPU: {pre['gpu']['name']}; PyTorch {pre['torch']}; Triton {pre['triton']}", flush=True)
    if args.preflight_only:
        return 0
    freeze = command_output([sys.executable, "-m", "pip", "freeze"], env=env)
    if freeze["returncode"]:
        parser.error("Could not capture installed dependencies")
    fingerprint = {
        "plan_sha256": sha256(plan_path), "source_sha256": plan["source_sha256"],
        "repositories": repos, "runner_sha256": sha256(__file__),
        "input_checks_sha256": sha256(HERE / "input_checks.py"),
        "case_ids": [case["case_id"] for case in cases], "seed": args.seed,
        "timeout_seconds": args.timeout, "python": sys.executable,
        "torch": pre["torch"], "triton": pre["triton"], "numpy": pre["numpy"],
        "cuda_runtime": pre["cuda_runtime"], "gpu": pre["gpu"],
        "hardware": args.hardware, "driver": pre["driver"],
        "requirements_sha256": hashlib.sha256(freeze["stdout"].encode()).hexdigest(),
        "compilation_environment": compilation_environment(env),
        "visible_devices": args.visible_devices,
    }
    if args.hardware == "metax":
        fingerprint["triton_target"] = pre["triton_target"]
    if metadata_path.exists():
        if not args.resume:
            parser.error("Output already contains a run. Use --resume or choose a new --output.")
        previous = json.loads(metadata_path.read_text())
        if previous["fingerprint"] != fingerprint:
            parser.error("Run configuration changed; choose a new output directory instead of mixing results.")
    else:
        atomic_json(metadata_path, {"started_at": timestamp(), "fingerprint": fingerprint,
                                   "initial_preflight": str(preflight_path),
                                   "workbook": str(args.workbook or plan["source_path"]),
                                   "argv": sys.argv, "environment": {key: env[key] for key in (
                                       "NINETOOTHED_BACKEND", "NINETOOTHED_PLATFORM",
                                       "NINETOOTHED_CACHE_DIR", "TRITON_CACHE_DIR", "PYTHONPATH",
                                   )}})
        (output / "requirements.txt").write_text(freeze["stdout"] + "\n")
        if args.hardware == "metax":
            snapshot = pre["hardware_snapshot"]
        else:
            try:
                snapshot = hardware_snapshot(args.hardware, full=True, env=env)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                snapshot = {"error": str(error)}
        atomic_json(output / "hardware.json", snapshot)
    (output / "cases").mkdir(exist_ok=True)
    for index, case in enumerate(cases, 1):
        latest = output / "cases" / case["case_id"] / "latest.json"
        if latest.exists() and args.resume:
            old = json.loads(latest.read_text())
            if old["status"] != "interrupted" and not (
                args.retry_failed and old["status"] != "passed"
            ):
                continue
        verify_baselines(plan, args.ntops, args.compiler, args.workbook)
        print(f"[{index}/{len(cases)}] {case['case_id']} {case['operator']}", flush=True)
        result, interrupted = execute_case(case, plan_path, output, env, args.timeout, args.seed)
        summary = write_reports(output, cases)
        print(f"  {result['status']} | recorded {summary['recorded']}/{len(cases)}", flush=True)
        if interrupted:
            print("Interrupted safely. Run the same command with --resume to continue.", flush=True)
            return 130
    summary = write_reports(output, cases)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status_counts"].get("passed", 0) == len(cases) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Stopped before starting another case.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"Preflight/configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2)
