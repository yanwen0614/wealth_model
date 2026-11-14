"""Bounded source/input snapshots and integrity checks for the probe generation."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .contracts import BASE, ROOT, digest, require, write_json


def git(*args: str, repo: Path = ROOT) -> bytes:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)
    return result.stdout


def snapshot(out: Path) -> dict:
    head = git("rev-parse", "HEAD").decode().strip()
    git("merge-base", "--is-ancestor", BASE, "HEAD")
    git("diff", "--exit-code", BASE, "--", "data", "training", "config", "train.py")
    sources = sorted((ROOT / "data").glob("*.py"))
    sources += sorted((ROOT / "scripts/research/causal_probe").glob("*.py"))
    sources += [ROOT / "scripts/research/causal_boundary_probe.py"]
    sources += sorted((ROOT / "tests/unit/scripts").glob("test_causal_boundary_probe*.py"))
    target = out / "source_snapshot"
    target.mkdir()
    entries = []
    for source in sources:
        relative = source.relative_to(ROOT)
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        require(len(data) <= 256 * 1024, "source_budget", str(relative))
        dest.write_bytes(data)
        entries.append({"path": relative.as_posix(), "sha256": digest(source), "bytes": len(data)})
    result = {"base": BASE, "head": head, "files": entries,
              "dirty_status": git("status", "--porcelain", "--untracked-files=normal").decode(),
              "historical_training_source_binding": False}
    write_json(out / "source_identity.json", result)
    return result


def verify_sources(out: Path) -> None:
    saved = json.loads((out / "source_identity.json").read_text(encoding="utf-8"))
    for item in saved["files"]:
        source = ROOT / item["path"]
        require(source.resolve().is_relative_to(ROOT.resolve()), "source_path", item["path"])
        require(digest(source) == item["sha256"], "source_changed", item["path"])
        require(digest(out / "source_snapshot" / item["path"]) == item["sha256"],
                "source_snapshot_changed", item["path"])


def manifest(out: Path) -> None:
    entries = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.json":
            require(not path.is_symlink() and path.resolve().is_relative_to(out.resolve()),
                    "artifact_path", str(path))
            entries.append({"path": path.relative_to(out).as_posix(), "size": path.stat().st_size,
                            "sha256": digest(path)})
    write_json(out / "MANIFEST.json", {"excludes_self": True, "files": entries})
