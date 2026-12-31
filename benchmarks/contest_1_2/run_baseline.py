"""Run the bundled contest validators against clean, explicitly selected baselines."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ntops", type=Path, required=True)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hardware", choices=("nvidia", "metax"), default="nvidia")
    args, remaining = parser.parse_known_args()
    root = Path(__file__).resolve().parent
    if any(value.split("=", 1)[0] in {"--plan", "--workbook"} for value in remaining):
        parser.error("This entry point uses the bundled plan and workbook")
    output = args.output.resolve()
    if output.is_relative_to(root / "results"):
        parser.error("Choose a new output directory outside the archived results")
    command = [
        sys.executable, "-u", str(root / "tools/run_validation.py"),
        "--plan", str(root / "data/plan.json"),
        "--workbook", str(root / "data/operator_cases.xlsx"),
        "--ntops", str(args.ntops.resolve()),
        "--compiler", str(args.compiler.resolve()),
        "--output", str(output), "--hardware", args.hardware,
        *remaining,
    ]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
