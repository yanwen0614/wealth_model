"""Cross-platform launcher for halfyear_gate1_run; mirrors halfyear_gate1_launch.ps1."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FOLD_CHOICES = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10")
OUTPUT_FILES = ("stdout.log", "stderr.log", "launcher.json", "child_start.json")


def utc_now():
    return datetime.now(UTC).isoformat()


def write_exclusive(path, payload):
    data = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with Path(path).open("xb") as handle:
        handle.write(data)


def check_output_absent(output_directory):
    for name in OUTPUT_FILES:
        if (Path(output_directory) / name).exists():
            raise FileExistsError("Child output already exists: " + name)


def invoke_halfyear_child(exe, argv, output_directory, tree):
    output_directory = Path(output_directory)
    tree = Path(tree)
    check_output_absent(output_directory)
    record = {
        "argv": [str(value) for value in argv],
        "executable": str(exe),
        "start": utc_now(),
        "environment": {"PYTHONPATH": str(tree), "CUDA_VISIBLE_DEVICES": "-1"},
    }
    env = {**os.environ, "PYTHONPATH": str(tree), "CUDA_VISIBLE_DEVICES": "-1"}
    try:
        with (output_directory / "stdout.log").open("xb") as stdout, \
                (output_directory / "stderr.log").open("xb") as stderr:
            process = subprocess.Popen([str(exe), *[str(value) for value in argv]], cwd=str(tree),
                                       env=env, stdout=stdout, stderr=stderr)
            record["pid"] = process.pid
            write_exclusive(output_directory / "child_start.json", record)
            exit_code = process.wait()
        record["end"] = utc_now()
        record["child_exit_code"] = exit_code
        record["status"] = "INCOMPLETE" if exit_code is None else "EXITED"
    except Exception as exc:  # noqa: BLE001 -- launcher must persist error evidence
        record["status"] = "ERROR"
        record["error"] = str(exc)
    finally:
        write_exclusive(output_directory / "launcher.json", record)
    if record["status"] != "EXITED":
        return 1
    return int(record["child_exit_code"])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preds", required=True)
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--generation", required=True)
    parser.add_argument("--parquet")
    parser.add_argument("--raw-market-dir", default="Z:/dev/kline/day")
    parser.add_argument("--status-db", default="Z:/dev/quant_data_dev.db")
    parser.add_argument("--index-dir", default="Z:/prd/kline_index/day")
    parser.add_argument("--python-exe")
    parser.add_argument("--fold", choices=FOLD_CHOICES, default="F1")
    parser.add_argument("--study-plan")
    parser.add_argument("--replay-a", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def local_python(tree):
    if os.name == "nt":
        return tree / ".venv" / "Scripts" / "python.exe"
    return tree / ".venv" / "bin" / "python"


def reparse_point(path):
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def launch_main(argv=None):
    args = parse_args(argv)
    if args.execute and args.dry_run:
        raise ValueError("Execute and DryRun are mutually exclusive")
    if not args.preds or not args.source_repo or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", args.generation):
        raise ValueError("Preds, SourceRepo and a safe single-segment Generation are required")
    tree = REPO_ROOT.resolve()
    python_exe = local_python(tree)
    executable = str(python_exe if python_exe.is_file() else (args.python_exe or ""))
    if not executable or not Path(executable).is_file():
        raise ValueError("PythonExe is required")
    base = tree / "tmp" / "halfyear_gate1_launch"
    for ancestor in (tree / "tmp", base):
        if ancestor.exists() and reparse_point(ancestor):
            raise ValueError("Reparse ancestor rejected")
    base.mkdir(parents=True, exist_ok=True)
    output = base / args.generation
    with (base / (args.generation + ".claim")).open("xb"):
        pass
    if output.exists():
        raise FileExistsError("Launcher generation already exists")
    output.mkdir()
    child_argv = ["-m", "scripts.research.halfyear_gate1_run", "--preds", args.preds,
                  "--source-repo", args.source_repo, "--generation", args.generation,
                  "--raw-market-dir", args.raw_market_dir, "--status-db", args.status_db,
                  "--index-dir", args.index_dir]
    if args.parquet:
        child_argv += ["--parquet", args.parquet]
    child_argv += ["--fold", args.fold]
    if args.study_plan:
        child_argv += ["--study-plan", args.study_plan]
    if args.replay_a:
        child_argv.append("--replay-a")
    child_argv.append("--execute" if args.execute else "--dry-run")
    return invoke_halfyear_child(executable, child_argv, output, tree)


if __name__ == "__main__":
    raise SystemExit(launch_main())
