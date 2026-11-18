"""Target-only static tool budget, separate from fake/own-child dynamic budget."""
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.research.commoninit_capacity_profile.handshake import exclusive_json
from scripts.research.commoninit_capacity_profile.native import Held
from scripts.research.commoninit_capacity_profile.policy import need


def main():
    destination = ROOT / "tmp/capacity_static_0001_round5"
    destination.mkdir(parents=True, exist_ok=False)
    previous = json.loads((ROOT / "tmp/capacity_static_0001_round4/RESULT.json").read_bytes())
    consumed = previous["elapsed_seconds"] + previous["prior_consumed_seconds"]
    targets = sorted(str(p) for p in Path(__file__).resolve().parent.glob("*.py"))
    targets.append(str(ROOT / "tests/unit/research/test_commoninit_capacity_profile.py"))
    targets.append(str(ROOT / "tests/unit/research/capacity_limit_fakes.py"))
    config = {"include": [],
        "typeCheckingMode": "basic", "pythonVersion": "3.12",
        "pythonPlatform": "Windows", "extraPaths": [str(ROOT)], "useLibraryCodeForTypes": False,
        "typeshedPath": "C:/Users/yanwen/AppData/Roaming/uv/tools/pyright/Lib/site-packages/pyright/dist/dist/typeshed-fallback",
        "venvPath": "D:/code/cnn_full_20260905/cnn", "venv": ".venv"}
    exclusive_json(destination / "pyrightconfig.json", config)
    tools = [("ruff", ["D:/code/cnn_full_20260905/cnn/.venv/Scripts/ruff.exe",
                       "check", "--no-cache", *targets]),
             ("pyright", ["C:/Program Files/nodejs/node.exe",
                "C:/Users/yanwen/AppData/Roaming/uv/tools/pyright/Lib/site-packages/pyright/dist/dist/pyright.js",
                "--project", str(destination / "pyrightconfig.json"), *targets])]
    started = time.monotonic()
    own = Held(-1)
    records = []
    try:
        for name, command in tools:
            record: dict[str, Any] = {"name": name, "command": command, "status": "STARTED",
                "final_peak_bytes": None, "max_combined_peak_bytes": 0}
            records.append(record)
            with (destination / (name + ".log")).open("xb") as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                held = Held(int(getattr(process, "_handle")))
                try:
                    record["identity"] = held.identity()
                    while True:
                        combined = own.memory()["peak"] + held.memory()["peak"]
                        record["max_combined_peak_bytes"] = max(combined, record["max_combined_peak_bytes"])
                        need(combined <= 1024**3, "static combined RSS limit")
                        need(time.monotonic() - started + consumed < 120, "static cumulative execution deadline")
                        need(log.tell() <= 16 * 1024**2, "static output limit")
                        code = held.exit_code()
                        if code is not None:
                            record["final_peak_bytes"] = held.memory()["peak"]
                            combined = own.memory()["peak"] + record["final_peak_bytes"]
                            record["max_combined_peak_bytes"] = max(combined, record["max_combined_peak_bytes"])
                            need(combined <= 1024**3, "final static combined RSS limit")
                            need(time.monotonic() - started + consumed < 120, "late static closure")
                            record.update(native_exit=code, held_wait=True, popen_exit=process.wait(timeout=2))
                            record["status"] = "PASS" if code == 0 else "TOOL_REPORTED_FAILURE"
                            break
                        time.sleep(.02)
                except BaseException as exc:  # noqa: BLE001
                    record.update(status="FAILED_OR_UNKNOWN", error=repr(exc))
                    record["native_exit"] = held.stop_wait(2)
                    process.wait(timeout=2)
                finally:
                    held.close()
            record["elapsed_chain_seconds"] = time.monotonic() - started
    finally:
        own.close()
    result = {"status": "PASS" if all(r["status"] == "PASS" for r in records) else "FAILED",
              "tools": records, "elapsed_seconds": time.monotonic() - started,
              "prior_consumed_seconds": consumed,
              "accounting": "same120s static budget; failed first round retained, no refund",
              "measurement_scope": "held tool roots plus own verifier; not allspawn attestation"}
    exclusive_json(destination / "RESULT.json", result)
    print(json.dumps(result))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
