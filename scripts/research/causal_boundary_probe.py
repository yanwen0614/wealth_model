"""Bounded synthetic causality evidence, with an explicit execution opt-in."""
from __future__ import annotations

import argparse
import traceback

from scripts.research.causal_probe.contracts import (
    CASES,
    FAULT_RULES,
    ProbeViolation,
    output_path,
    write_json,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New local tmp/causal_probe_<generation>")
    parser.add_argument("--expected-head", required=True, help="Explicit frozen CNN commit, full 40-character SHA")
    parser.add_argument("--execute", action="store_true", help="Requires the allocated serial resource window")
    parser.add_argument("--owner", action="store_true", help="Hold real child processes and publish receipts")
    parser.add_argument("--case", choices=(*CASES, "prepare", "announcements"))
    parser.add_argument("--quant-repo", help="Optional local quant repo; Git object reads only")
    parser.add_argument("--quant-commit", help="Optional full 40-character quant commit")
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error("No execution: --execute is required after serial-window authorization")
    if args.owner:
        if args.case:
            parser.error("--owner and --case are mutually exclusive")
        from scripts.research.causal_probe.owner import run_owner

        return run_owner(args)
    if args.case is None:
        parser.error("Supply --owner or one --case")
    out = output_path(args.out, existing=True)
    report = {"case": args.case, "status": "INCOMPLETE", "synthetic_only": True,
              "historical_tenfold_causality_verified": False, "source_PIT_verified": False,
              "bitwise_retraining_verified": False}
    code = 1
    try:
        from scripts.research.causal_probe.provenance import verify_sources

        verify_sources(out, args.expected_head)
        if args.case == "prepare":
            from scripts.research.causal_probe.fixtures import prepare_inputs
            from scripts.research.causal_probe.quant_source import freeze_quant

            report["inputs"] = prepare_inputs(out)
            report["quant"] = freeze_quant(out, args.quant_repo, args.quant_commit)
        elif args.case == "announcements":
            from scripts.research.causal_probe.announcements import run_announcements

            report["announcements"] = run_announcements(out)
        else:
            from scripts.research.causal_probe.cases import run_case

            run_case(out, args.case, report)
        verify_sources(out, args.expected_head)
        report["status"], code = "PASS", 0
        if args.case == "announcements" and report["announcements"]["status"] == "BLOCKED":
            report["status"] = "BLOCKED"
    except ProbeViolation as exc:
        report.update(rule=exc.rule, detail=exc.detail)
        if FAULT_RULES.get(args.case) == exc.rule:
            report["status"], code = "DETECTED_FAULT", 10
        else:
            report["status"] = "FAIL_INVARIANT"
    except Exception as exc:  # noqa: BLE001 - preserve the failed child evidence; never count as detected fault
        report.update(status="ERROR", error=type(exc).__name__, detail=str(exc), traceback=traceback.format_exc())
    write_json(out / ("report_" + args.case + ".json"), report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
