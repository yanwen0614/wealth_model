"""ENTRY0002 authority, early one-shot consumption and source/material bindings."""
import json
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from .policy import BASE_COMMIT, BASE_TREE, CANDIDATE
from .wire import check, digest, need, raw_read, write

ROOT = Path(__file__).resolve().parents[3]
BASE_EXE = Path("C:/Users/yanwen/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe")
VENV_SITE = Path("D:/code/cnn_full_20260905/cnn/.venv/Lib/site-packages")
EVIDENCE_PARENT = Path("D:/code/cnn_evidence")
BIND_FIELDS = ("go_sha256", "job_id", "nonce", "execution_commit", "execution_tree", "materials_sha256")


def claim_go(raw, expected_sha, *, parent=EVIDENCE_PARENT, deadline, clock=time.monotonic, writer=write):
    check(deadline, clock=clock)
    need(digest(raw) == expected_sha, "GO raw SHA differs")
    go = json.loads(raw)
    need(go.get("schema") == "capacity-profile-entry-0002-runtime-go-v1"
         and go.get("status") == "CAPACITY_PROFILE_RUN_GO" and type(go.get("maximum_attempts")) is int
         and go["maximum_attempts"] == 1, "one-shot real profile GO required; DRAFT is not authority")
    need(type(go.get("nonce")) is str and re.fullmatch("[0-9a-f]{64}", go["nonce"]), "GO nonce invalid")
    need(type(go.get("job_id")) is str and re.fullmatch("capacity_profile_entry_0002_[A-Za-z0-9_]+", go["job_id"]),
         "GO job name invalid")
    root = Path(go["evidence_root"])
    need(parent.resolve(strict=True) == parent.absolute(), "trusted evidence parent is a link/alias")
    need(root.is_absolute() and root.name == go["job_id"] and root.parent.resolve(strict=True) == parent.resolve(strict=True),
         "GO evidence root is not the fixed trusted fresh child")
    root = root.parent.resolve(strict=True) / root.name
    root.mkdir()  # Existing root, including a partial consumption, is never reusable.
    claim = {"go_sha256": expected_sha, "nonce": go["nonce"], "job_id": go["job_id"],
             "root": str(root), "absolute_deadline": deadline, "status": "CONSUMED"}
    try:
        writer(root / "GO_CONSUMED.json", claim, deadline=deadline, clock=clock)
    except BaseException as exc:
        setattr(exc, "claim_root", root)
        raise
    check(deadline, clock=clock)
    return go, root, claim


def binding(go, go_sha):
    return {key: go_sha if key == "go_sha256" else go[key] for key in BIND_FIELDS}


def same_binding(value, expected):
    need(type(value) is dict and value.get("binding") == expected, "GO/job/nonce/source binding differs")


def verify_materials(go, *, deadline, clock=time.monotonic, git=subprocess.check_output):
    check(deadline, clock=clock)
    need(go.get("limits") == asdict(CANDIDATE) and type(go.get("maximum_actual_optimizer_updates")) is int
         and go["maximum_actual_optimizer_updates"] == 0,
         "fixed candidate limits/zero-update scope differ")
    need(Path(go["execution_root"]).resolve(strict=True) == ROOT
         and Path(go["actual_python"]).resolve(strict=True) == BASE_EXE.resolve(strict=True)
         and Path(go["shared_venv_site"]).resolve(strict=True) == VENV_SITE.resolve(strict=True),
         "fixed execution/basePython/site path differs")
    raw = raw_read(go["materials_path"])
    need(digest(raw) == go["materials_sha256"], "materials pin differs after GO consumption")
    material = json.loads(raw)
    need(material["production_base_commit"] == BASE_COMMIT and material["production_base_tree"] == BASE_TREE,
         "production provenance differs")
    for argument, key in (("HEAD", "execution_commit"), ("HEAD^{tree}", "execution_tree")):
        check(deadline, clock=clock)
        observed = git(["git", "--no-optional-locks", "-C", str(ROOT), "rev-parse", argument],
                       timeout=min(10, deadline - clock())).decode().strip()
        need(observed == go[key], "execution leaf identity differs: " + key)
    dirty = git(["git", "--no-optional-locks", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"],
                timeout=min(10, deadline - clock()))
    need(not dirty.strip(), "execution worktree is dirty")
    pins_raw = raw_read(material["production43_source_pins_path"])
    need(digest(pins_raw) == "e43a56f95196ac7be8c977d9ad975ff307cedca87c6aa3f7e4782e6d80da015f",
         "production43 original binding differs")
    production = json.loads(pins_raw)
    need(len(production) == 43, "production43 cardinality differs")
    controller = material["controller_files"]
    expected = {p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.glob("*.py")}
    expected |= {"scripts/__init__.py", "scripts/research/__init__.py"}
    need(set(controller) == expected, "complete private controller source pins required")
    for entries, lf in ((production, True), (controller, False)):
        for name, pin in entries.items():
            check(deadline, clock=clock)
            path = (ROOT / name).resolve(strict=True)
            need(path.is_relative_to(ROOT) and path.suffix == ".py", "source pin escapes reviewed code")
            value = raw_read(path)
            expected_sha = pin["lf_sha256"] if lf else pin
            need(digest(value.replace(b"\r\n", b"\n") if lf else value) == expected_sha,
                 "source pin differs: " + name)
    need(set(material["module_versions"]) == {"torch", "numpy", "pyarrow"}, "exact three module versions required")
    need(all(type(v) is str and v and "TO_BIND" not in v for v in material["module_versions"].values()),
         "runtime module versions are unbound")
    check(deadline, clock=clock)
    return material
