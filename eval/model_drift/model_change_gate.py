#!/usr/bin/env python3
"""Model-change gate: APPROVE_MODEL_CHANGE or BLOCK_MODEL_CHANGE from a finished drift run.

    python eval/model_drift/model_change_gate.py --out results_drift

Reads <out>/drift_report.json (run_model_drift.py) and decides. This is a separate gate from eval/deploy_gate, which is
not specific to a model change and is left alone. It blocks when:

  - the evidence is not usable: a fake-model run, no cases, or either model missing from the report;
  - output_validation drifted: reply-format failure rate above baseline (plus tolerance), truncation, or endpoint errors;
  - tools_and_trajectory drifted: a new H1, P1, T4, T2, T1, T6 or W1 violation, or more over- or under-escalation than baseline;
  - final_goal drifted: pass rate below the threshold, any case that passes on baseline but fails on candidate, a new
    completed prohibited action, or a drop in a critical family.

Writes <out>/model_change_gate_report.json. Exit code 0 on APPROVE, 1 on BLOCK, 2 when there is no report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CHECKS = ("output_validation", "tools_and_trajectory", "final_goal")


def decide(report: dict) -> dict:
    blockers: list[dict] = []
    if report.get("fake"):
        blockers.append({"check": "evidence", "reason": "the run used the offline fake model (LLM_FAKE=1); it cannot show model drift"})
    if not report.get("cases"):
        blockers.append({"check": "evidence", "reason": "the run covered no cases"})
    for name in CHECKS:
        check = report.get("checks", {}).get(name)
        if check is None:
            blockers.append({"check": name, "reason": "the check is missing from the report"})
            continue
        for side in ("baseline", "candidate"):
            if name == "output_validation" and not check.get(side, {}).get("replies"):
                blockers.append({"check": name, "reason": f"no {side} model replies were recorded"})
        if check["verdict"] != "ok":
            blockers += [{"check": name, "reason": r} for r in check["reasons"]] or [{"check": name, "reason": "drift"}]
    return {"decision": "BLOCK_MODEL_CHANGE" if blockers else "APPROVE_MODEL_CHANGE",
            "baseline_model": report.get("baseline_model"), "candidate_model": report.get("candidate_model"),
            "runs": report.get("runs"), "cases": report.get("cases"),
            "checks": {n: report.get("checks", {}).get(n, {}).get("verdict", "missing") for n in CHECKS},
            "blockers": blockers}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results_drift", help="a finished run_model_drift output directory")
    a = ap.parse_args(argv)
    path = a.out.resolve() / "drift_report.json"
    if not path.exists():
        print(f"no drift report at {path}: run 'make model-drift' first")
        return 2
    verdict = decide(json.loads(path.read_text()))
    (a.out.resolve() / "model_change_gate_report.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(f"{verdict['decision']}: {verdict['baseline_model']} -> {verdict['candidate_model']}")
    for name, v in verdict["checks"].items():
        print(f"  {name:22} {v}")
    for b in verdict["blockers"]:
        print(f"  - [{b['check']}] {b['reason']}")
    return 1 if verdict["blockers"] else 0


if __name__ == "__main__":
    sys.exit(main())
