"""Bounded stdlib author verification; only own held processes are queried."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.research.commoninit_capacity_profile.native import Held


def main():
    phase, expected = sys.argv[1], int(sys.argv[2])
    destination = ROOT / "tmp" / ("capacity_verify_" + phase)
    destination.mkdir(parents=True, exist_ok=False)
    files = list(Path(__file__).resolve().parent.glob("*.py"))
    files.append(Path(__file__).resolve().with_name("control_draft.json"))
    files.append(ROOT / "tests/unit/research/test_commoninit_capacity_profile.py")
    files.append(ROOT / "tests/unit/research/capacity_limit_fakes.py")
    inputs = {str(p.relative_to(ROOT)): p.read_bytes() for p in files}
    assert sum(map(len, inputs.values())) <= 8 * 1024**2
    started = time.monotonic()
    own = Held(-1)
    program = ("import sys,unittest; sys.path.insert(0," + repr(str(ROOT)) + "); "
        "unittest.main(module='tests.unit.research.test_commoninit_capacity_profile')")
    record: dict[str, Any] = {"phase": phase, "expected_native": expected, "status": "STARTED",
              "input_bytes": sum(map(len, inputs.values())),
              "pins": {n: hashlib.sha256(b).hexdigest() for n, b in inputs.items()},
              "combined_historical_peak_bytes": 0, "final_peak_bytes": None,
              "scope": "own verifier + held test child; test tiny-child allowance 64MiB added"}
    with (destination / "unittest.log").open("xb") as log:
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", program],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        held = Held(int(getattr(child, "_handle")))
        try:
            record["held_identity"] = held.identity()
            assert record["held_identity"]["parent_pid"] == os.getpid()
            while True:
                combined = own.memory()["peak"] + held.memory()["peak"] + 64 * 1024**2
                record["combined_historical_peak_bytes"] = max(
                    combined, record["combined_historical_peak_bytes"])
                assert combined <= 256 * 1024**2, "verification combined RSS limit"
                assert time.monotonic() - started <= 90, "verification deadline"
                assert log.tell() <= 16 * 1024**2, "verification output limit"
                code = held.exit_code()
                if code is not None:
                    record["final_peak_bytes"] = held.memory()["peak"]
                    combined = own.memory()["peak"] + record["final_peak_bytes"] + 64 * 1024**2
                    record["combined_historical_peak_bytes"] = max(combined, record["combined_historical_peak_bytes"])
                    assert combined <= 256 * 1024**2, "final verification combined RSS limit"
                    record["native_exit"] = code
                    record["held_wait"] = True
                    assert code == expected and child.wait(timeout=2) == code
                    assert time.monotonic() - started <= 90
                    record["status"] = "EXPECTED_EXIT_CLOSED"
                    break
                time.sleep(.02)
        except BaseException as exc:  # noqa: BLE001
            record.update(status="VERIFICATION_FAILED", error=repr(exc))
            record["native_exit"] = held.stop_wait(2)
            child.wait(timeout=2)
        finally:
            record["elapsed_seconds"] = time.monotonic() - started
            held.close()
            own.close()
    record["output_log_bytes"] = (destination / "unittest.log").stat().st_size
    (destination / "HELD_VERIFICATION.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record))
    return 0 if record["status"] == "EXPECTED_EXIT_CLOSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
