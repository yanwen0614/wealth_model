"""Optional frozen local quant Git objects; exact functions, not the full exporter."""
from __future__ import annotations

import ast
import importlib.util
import re
import typing
from pathlib import Path
from typing import Any, cast

from .contracts import ROOT, digest, require, write_json
from .provenance import git

PATHS = ("src/core/factor/_shared_utils.py", "src/core/factor/financial_preprocessor.py")


def freeze_quant(out: Path, repo: str | None, commit: str | None) -> dict:
    if repo is None or commit is None:
        result = {"status": "BLOCKED", "reason": "explicit local quant repo and full commit required",
                  "full_source_PIT_verified": False}
    else:
        root = Path(repo).absolute()
        require(root.drive.lower() == ROOT.drive.lower() and not str(root).startswith("\\\\"),
                "quant_path", "same local drive only")
        require(bool(re.fullmatch(r"[0-9a-f]{40}", commit)), "quant_commit", "full SHA required")
        require(git("rev-parse", commit + "^{commit}", repo=root).decode().strip() == commit,
                "quant_commit", "commit identity")
        folder = out / "quant_source"
        folder.mkdir()
        entries = []
        for path in PATHS:
            blob = git("show", commit + ":" + path, repo=root)
            require(len(blob) <= 256 * 1024, "quant_source_budget", path)
            dest = folder / Path(path).name
            dest.write_bytes(blob)
            entries.append({"path": path, "snapshot": dest.name, "sha256": digest(dest),
                            "git_blob": git("rev-parse", commit + ":" + path, repo=root).decode().strip()})
        result = {"status": "FROZEN_FUNCTION_SOURCE_ONLY", "repo": str(root), "commit": commit,
                  "files": entries, "full_source_PIT_verified": False}
    write_json(out / "quant_identity.json", result)
    return result


def load_functions(out: Path, identity: dict):
    import numpy as np
    import pandas as pd

    folder = out / "quant_source"
    for item in identity["files"]:
        require(digest(folder / item["snapshot"]) == item["sha256"], "quant_source_changed", item["path"])
    source = folder / "_shared_utils.py"
    spec = importlib.util.spec_from_file_location("probe_frozen_quant_shared", source)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load frozen quant shared functions")
    shared = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    text = (folder / "financial_preprocessor.py").read_text(encoding="utf-8-sig")
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FinancialFactorPreprocessor")
    names = {"_dedupe_consolidated_report", "_effective_report_date", "_asof_cum_matrix"}
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    constants = [n for n in cls.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "_CONSOLIDATED_TYPES" for t in n.targets)]
    require(len(nodes) == 3 and len(constants) == 1, "quant_function_scope", "expected exact methods")
    cls.body, cls.bases, cls.decorator_list = constants + nodes, [], []
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    namespace: dict[str, Any] = {"np": np, "pd": pd, "cast": cast, "Optional": typing.Optional,
                                 "_next_trade_date_series": shared._next_trade_date_series}
    exec(compile(module, str(folder / "financial_preprocessor.py"), "exec"), namespace)
    return shared, namespace["FinancialFactorPreprocessor"], {
        "scope": "exact shared module + three extracted unchanged financial static methods; no exporter/TTM/final F80 claim",
        "financial_methods": sorted(names), "class_constant": "_CONSOLIDATED_TYPES"}
