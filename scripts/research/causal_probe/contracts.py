"""Probe contracts; independent of production selection and scientific libraries."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

BASE = "7da388071b8d58eeccf1ae281b4f2d7a1c103ea4"
ROOT = Path(__file__).resolve().parents[3]
SEQ, HORIZON = 60, 10
TRAIN = ("2019-10-01", "2020-03-31")
VAL = ("2020-04-01", "2020-09-30")
TEST = ("2020-10-01", "2021-03-31")
CUT = "2020-01-15"
CASES = ("positive", "context58", "end_extra", "feature_shift")
FAULT_RULES = {"context58": "selected_rows", "end_extra": "selected_rows",
               "feature_shift": "prefix_features"}


class ProbeViolation(AssertionError):
    """An identified invariant failure, distinct from infrastructure exceptions."""

    def __init__(self, rule: str, detail: str):
        super().__init__(f"{rule}: {detail}")
        self.rule = rule
        self.detail = detail


def require(condition: bool, rule: str, detail: str) -> None:
    if not condition:
        raise ProbeViolation(rule, detail)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def output_path(value: str, *, existing: bool = False) -> Path:
    """Only dedicated local tmp generations in this checkout are accepted."""
    path = Path(value).absolute()
    tmp = ROOT / "tmp"
    if path.anchor.startswith("\\\\") or not path.resolve().is_relative_to(tmp.resolve()):
        raise ValueError("Output must be a local generation under this worktree tmp")
    if path == tmp or not path.name.startswith("causal_probe_"):
        raise ValueError("Expected tmp/causal_probe_<unique-generation>")
    if existing and not path.is_dir():
        raise ValueError("Generation directory does not exist")
    return path


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
