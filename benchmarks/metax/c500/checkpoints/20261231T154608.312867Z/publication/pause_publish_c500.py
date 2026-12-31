#!/usr/bin/env python3
"""Pause the original C500 scan and publish a checkpoint from a separate worktree."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time


OWNER = "zhuyuxiaoxiao"
BRANCH = "platform/metax-c500"
LOCAL_BRANCH = "publish/metax-c500"
BASELINES = {"ntops.lab": "17b1dbd602fbbc84f35a5d37849becf6d8d72532",
             "ninetoothed": "4295e9c767805b619418f9ab8d0692f186772b1b"}
URL = f"https://github.com/{OWNER}/ntops.lab.git"


def checksum(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def git(repo, *args, capture=True, timeout=60):
    command = ["git", "-C", str(repo), *args]
    result = subprocess.run(command, check=True, text=True,
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE if capture else None, timeout=timeout)
    return result.stdout.strip() if capture else ""


def matching_processes(workspace, proc_root=Path("/proc")):
    workspace = Path(workspace).resolve()
    script = str(workspace / "c500-validation/run_validation.py")
    output = workspace / "results/c500-baseline"
    result = {"controllers": [], "workers": []}
    for directory in proc_root.iterdir():
        if not directory.name.isdigit() or int(directory.name) == os.getpid():
            continue
        try:
            args = [os.fsdecode(part) for part in (directory / "cmdline").read_bytes().split(b"\0") if part]
        except OSError:
            continue
        if script not in args:
            continue
        def option(name):
            try:
                return args[args.index(name) + 1]
            except (ValueError, IndexError):
                return None
        if "--worker" in args or "--preflight-worker" in args:
            target = option("--result")
            if target and Path(target).resolve().is_relative_to(output):
                result["workers"].append(int(directory.name))
        elif option("--output") and Path(option("--output")).resolve() == output:
            result["controllers"].append(int(directory.name))
    return result


def stop_scan(workspace, timeout=60):
    processes = matching_processes(workspace)
    if len(processes["controllers"]) > 1:
        raise ValueError(f"Multiple matching controllers; no signal sent: {processes}")
    if processes["controllers"]:
        pid = processes["controllers"][0]
        print(f"Requesting safe pause of C500 controller {pid}", flush=True)
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        processes = matching_processes(workspace)
        if not processes["controllers"] and not processes["workers"]:
            print("C500 controller and associated workers have exited", flush=True)
            return
        time.sleep(0.25)
    raise ValueError(f"Related processes have not exited; no checkpoint copied: {processes}")


def baseline_state(workspace):
    for name, expected in BASELINES.items():
        repo = workspace / name
        if git(repo, "rev-parse", "HEAD") != expected:
            raise ValueError(f"Original {name} HEAD changed; preserve this checkout and inspect it first")
        if git(repo, "status", "--porcelain"):
            raise ValueError(f"Original {name} is not clean; preserve changes before publication")


def snapshot(workspace, destination):
    """Copy frozen raw evidence. Caller holds the old validator's run lock."""
    workspace, destination = Path(workspace).resolve(), Path(destination)
    output = workspace / "results/c500-baseline"
    tools = workspace / "c500-validation"
    metadata = json.loads((output / "run_metadata.json").read_text())
    fingerprint = metadata["fingerprint"]
    expected_files = {
        tools / "run_validation.py": fingerprint["runner_sha256"],
        tools / "input_checks.py": fingerprint["input_checks_sha256"],
        tools / "plan.json": fingerprint["plan_sha256"],
        tools / "operator_test_list.xlsx": fingerprint["source_sha256"],
    }
    for path, expected in expected_files.items():
        if checksum(path) != expected:
            raise ValueError(f"Historical run tool/input changed: {path}; do not substitute a newer runner")
    for label, repo in (("ntops_lab", "ntops.lab"), ("ninetoothed", "ninetoothed")):
        if fingerprint["repositories"][label]["commit"] != BASELINES[repo]:
            raise ValueError("Run metadata does not describe the expected original C500 source")
    selected = fingerprint["case_ids"]
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate case IDs in run metadata")
    plan = json.loads((tools / "plan.json").read_text())
    known = {item["case_id"] for item in plan["cases"]}
    if not set(selected).issubset(known):
        raise ValueError("Run selection differs from its historical plan")
    manifest_source = workspace / "ntops.lab/src/ntops_lab/operator_manifest.json"
    if checksum(manifest_source) != plan["manifest_sha256"]:
        raise ValueError("Operator manifest differs from the historical plan")
    rows = []
    for case_id in selected:
        path = output / "cases" / case_id / "latest.json"
        if path.exists():
            item = json.loads(path.read_text())
            if item["case_id"] != case_id or item["status"] == "running":
                raise ValueError(f"Nonterminal or inconsistent latest record: {path}")
            log = Path(item["log_file"]).resolve()
            if not log.is_relative_to(output) or not log.is_file():
                raise ValueError(f"Case log is missing or outside the run: {log}")
            rows.append(item)
    counts = dict(Counter(item["status"] for item in rows))
    summary = {
        "scope": "partial linked-spec correctness checkpoint; no latency measurements",
        "planned": len(selected), "recorded": len(rows),
        "remaining": len(selected) - sum(item["status"] != "interrupted" for item in rows),
        "status_counts": counts,
        "numeric_check_passed": sum(item.get("spec_check_passed") is True for item in rows),
        "configuration_matched": sum(item.get("configuration_status") == "matched" for item in rows),
    }
    summary["partial"] = summary["remaining"] != 0
    destination.mkdir(parents=True, exist_ok=False)
    copied = []
    def copy_file(source, relative):
        source = Path(source)
        target = destination / relative
        if source.is_symlink():
            raise ValueError(f"Do not archive symlinked evidence: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        source_hash = checksum(source)
        if checksum(target) != source_hash:
            raise ValueError(f"Copy checksum mismatch: {source}")
        copied.append({"source_path": str(source), "archive_path": str(relative),
                       "sha256": source_hash, "bytes": target.stat().st_size})
    for name in ("run_metadata.json", "summary.json", "results.csv", "requirements.txt", "hardware.json", "console.log"):
        path = output / name
        if path.is_file():
            copy_file(path, Path("raw") / name)
    for section in ("cases", "preflights"):
        if (output / section).exists():
            for path in sorted((output / section).rglob("*")):
                if path.is_file() and path.suffix in {".json", ".log"}:
                    copy_file(path, Path("raw") / path.relative_to(output))
    for name in ("run_validation.py", "input_checks.py", "plan.json", "operator_test_list.xlsx",
                 "run_c500_validation.sh", "README.md"):
        path = tools / name
        if path.is_file():
            copy_file(path, Path("historical-tools") / name)
    copy_file(manifest_source, Path("source/operator_manifest.json"))
    copy_file(Path(__file__).resolve(), Path("publication/pause_publish_c500.py"))
    summary["original_summary_matches_derived_counts"] = all(
        json.loads((output / "summary.json").read_text()).get(key) == summary[key]
        for key in ("planned", "recorded", "remaining", "status_counts", "numeric_check_passed", "configuration_matched")
    )
    atomic_json(destination / "snapshot_summary.json", summary)
    atomic_json(destination / "source_map.json", {"files": copied,
                "provenance": "Raw evidence is copied byte-for-byte. Absolute paths inside original records are preserved; use this mapping to locate archived files."})
    settings = fingerprint.get("precision_settings", "not explicitly recorded by the historical runner")
    text = f"""# C500 correctness checkpoint

This checkpoint contains {summary['recorded']} recorded cases out of {summary['planned']} planned cases,
with {summary['remaining']} remaining. Counts: {json.dumps(counts, sort_keys=True)}.
It is not a latency benchmark or a compiler optimization result.

Tested source commits:

- ntops.lab: `{BASELINES['ntops.lab']}`
- ninetoothed: `{BASELINES['ninetoothed']}`

The commit publishing these files is a data/documentation commit. It must not replace
the tested source commits above. The historical runner and input checks are copied
from the actual cloud run and verified against its recorded hashes.

Precision settings: {json.dumps(settings, ensure_ascii=False)}.
The old default run must not be relabelled as the later C550 IEEE experiment.

`raw/` contains original records. `snapshot_summary.json` recomputes counts from
latest records; `source_map.json` maps original absolute paths to archived paths.
Inputs were generated by the original specs with the recorded seed; tensor payloads
were not dumped. Memory measurements are PyTorch allocator peaks, not total VRAM.
Caches and virtual environments are excluded.

The original cloud checkouts, virtual environment and result directory are retained.
Resume from the original `/root/ntops-c500/ntops.lab` and the original wrapper command.
Do not pull this publication commit into the original baseline checkout for resume.
"""
    (destination / "README.md").write_text(text)
    hashes = []
    for path in sorted(destination.rglob("*")):
        if path.is_file():
            hashes.append(f"{checksum(path)}  {path.relative_to(destination)}\n")
    (destination / "MANIFEST.sha256").write_text("".join(hashes))
    return summary


def publication_worktree(workspace, offline=False):
    repo = workspace / "ntops.lab"
    if "personal" not in git(repo, "remote").splitlines():
        git(repo, "remote", "add", "personal", URL)
    allowed = {URL, f"git@github.com:{OWNER}/ntops.lab.git",
               f"git@github-{OWNER}:{OWNER}/ntops.lab.git"}
    for options in (("remote", "get-url", "personal"), ("remote", "get-url", "--push", "personal")):
        if git(repo, *options) not in allowed:
            raise ValueError("personal remote does not point to the intended personal fork; preserved without changes")
    if not offline:
        git(repo, "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=1", "-c", "http.lowSpeedTime=30",
            "fetch", "personal", f"refs/heads/{BRANCH}:refs/remotes/personal/{BRANCH}")
    publication = workspace / "ntops.lab-c500-publish"
    if publication.exists():
        if git(publication, "branch", "--show-current") != LOCAL_BRANCH:
            raise ValueError(f"Existing publication directory is on another branch: {publication}")
        if git(publication, "status", "--porcelain"):
            raise ValueError(f"Publication worktree contains uncommitted changes: {publication}")
        if not offline:
            git(publication, "merge", "--ff-only", f"personal/{BRANCH}")
    else:
        if offline:
            git(repo, "worktree", "add", "-b", LOCAL_BRANCH, str(publication), BASELINES["ntops.lab"])
        else:
            git(repo, "worktree", "add", "--track", "-b", LOCAL_BRANCH, str(publication), f"personal/{BRANCH}")
    return publication


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.home() / "ntops-c500")
    parser.add_argument("--push", action="store_true", help="Push the committed checkpoint to the exact personal MetaX branch")
    parser.add_argument("--offline", action="store_true", help="Create a checkpoint commit/bundle without GitHub access; push later from an authenticated local terminal")
    args = parser.parse_args()
    if args.offline and args.push:
        parser.error("--offline cannot be combined with --push")
    workspace = args.workspace.resolve()
    output = workspace / "results/c500-baseline"
    if not (output / "run_metadata.json").is_file():
        raise ValueError(f"No original C500 run metadata at {output}")
    baseline_state(workspace)
    stop_scan(workspace)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    receipts = workspace / "results/c500-publication"
    receipts.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another controller owns the original run lock; no snapshot copied") from None
        if any(matching_processes(workspace).values()):
            raise ValueError("Related validation processes reappeared; no snapshot copied")
        baseline_state(workspace)
        with tempfile.TemporaryDirectory(prefix=".c500-checkpoint-", dir=receipts) as tmp:
            staging = Path(tmp) / "checkpoint"
            summary = snapshot(workspace, staging)
            frozen = receipts / f"checkpoint-{stamp}"
            staging.replace(frozen)
    print("Checkpoint copied:", frozen, flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    publication = publication_worktree(workspace, args.offline)
    relative = Path("benchmarks/metax/c500/checkpoints") / stamp
    destination = publication / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(frozen, destination)
    # The repository normally ignores *.log. Include logs only inside this
    # explicitly bounded, checksum-verified evidence directory.
    git(publication, "add", "-f", "--", str(relative))
    staged = git(publication, "diff", "--cached", "--name-only").splitlines()
    if not staged or any(not name.startswith(str(relative) + "/") for name in staged):
        raise ValueError("Unexpected staged files; index preserved for inspection")
    git(publication, "diff", "--cached", "--check", "--", str(relative / "README.md"),
        str(relative / "snapshot_summary.json"), str(relative / "source_map.json"), str(relative / "publication"))
    # Use existing Git identity where available; fallback is the known owner's
    # public GitHub noreply identity, scoped to this commit only.
    name = subprocess.run(["git", "-C", str(publication), "config", "user.name"], text=True, capture_output=True).stdout.strip() or OWNER
    email = subprocess.run(["git", "-C", str(publication), "config", "user.email"], text=True, capture_output=True).stdout.strip() or f"261342920+{OWNER}@users.noreply.github.com"
    git(publication, "-c", f"user.name={name}", "-c", f"user.email={email}", "commit", "-m", "Archive partial C500 correctness checkpoint", capture=False)
    commit = git(publication, "rev-parse", "HEAD")
    bundle = receipts / f"c500-checkpoint-{stamp}.bundle"
    git(publication, "bundle", "create", str(bundle), LOCAL_BRANCH, f"^{BASELINES['ntops.lab']}")
    receipt = {"publication_commit": commit, "repository": f"{OWNER}/ntops.lab", "remote_branch": BRANCH,
               "publication_worktree": str(publication), "checkpoint_directory": str(relative),
               "tested_source_commits": BASELINES, "snapshot": str(frozen), "bundle": str(bundle),
               "push_status": "not_requested", "resume_original_workspace": str(workspace)}
    receipt_path = receipts / f"publication-{stamp}.json"
    atomic_json(receipt_path, receipt)
    baseline_state(workspace)
    if args.push:
        try:
            git(publication, "-c", "http.version=HTTP/1.1", "push", "personal", f"HEAD:refs/heads/{BRANCH}", capture=False)
            receipt["push_status"] = "push_command_succeeded"
        except (subprocess.SubprocessError, OSError):
            receipt["push_status"] = "push_failed_or_not_confirmed"
            atomic_json(receipt_path, receipt)
            print(f"Push was not confirmed. Checkpoint and commit are retained. Bundle for an authenticated local terminal: {bundle}", file=sys.stderr)
            return 3
        atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
    print(f"Publication URL after successful push: https://github.com/{OWNER}/ntops.lab/tree/{commit}/{relative}")
    print("Original baseline remains paused and unchanged; resume with the original wrapper.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Publication interrupted; retain the original baseline and any saved checkpoint.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError) as error:
        print(f"Publication stopped: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, file=sys.stderr)
        raise SystemExit(2)
