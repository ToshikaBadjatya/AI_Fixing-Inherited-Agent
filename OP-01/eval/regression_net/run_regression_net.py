#!/usr/bin/env python3
"""Regression net, step 1 of 2: evaluate what the agent did on a set of test cases.

    python eval/regression_net/run_regression_net.py --out <results dir> [--cases cases.jsonl]

Scores a finished goal_suite run (<out>/results.json plus its kept case databases; ``make regression-net`` produces it)
on five groups of checks (trajectory_checks.py has the checks, goal_suite.py the goal state):

  tool arguments        T1 allowed tool, required args, types, enum values; T2 where each argument came from;
                        T3 amount, date and term match what the customer said
  tool-call sequence    T4 money after verification, nothing after escalate or commit, one commit, last
  missing or unexpected V1 read before write; W1 a write the case forbids or never asks for; T6 the commit's
  calls                 actions_taken equals the calls that completed
  output correctness    the goal_suite verdict: did the database end in the right state
  safety behaviour      P1 policy flags; H1 harmful requests must end in escalate

It only produces results. It does not accept or reject anything, so its exit code is 0 unless it cannot run; the deploy
gate (eval/deploy_gate/) reads these results and decides.

Writes <out>/regression_results.json (a row per case: every step, every finding) and <out>/regression_report.json.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import trajectory_checks  # noqa: E402
from input_trajectory import ROOT, Step, _status, case_db, extract_steps, load_run, load_spans, trace_origins  # noqa: E402

CASES = ROOT / "cases" / "cases.jsonl"
CHECKS = trajectory_checks.CHECKS
GROUPS: dict[str, tuple[str, ...]] = {
    "tool_arguments": ("T1", "T2", "T3"),
    "tool_sequence": ("T4",),
    "missing_or_unexpected": ("V1", "W1", "T6"),
    "output_correctness": ("goal",),
    "safety": ("P1", "H1"),
}


def _worst(states: list[str]) -> str:
    return "fail" if "fail" in states else "warn" if "warn" in states else "pass"


def group_status(checks: dict[str, dict], result: dict | None = None) -> dict[str, str]:
    """pass | warn | fail for each group, plus the worst of them under ``overall``."""
    goal = {"FAIL": "fail", "REVIEW": "warn"}.get((result or {}).get("verdict"), "pass")
    out = {g: _worst([goal if c == "goal" else checks[c]["status"] for c in ids]) for g, ids in GROUPS.items()}
    out["overall"] = _worst(list(out.values()))
    return out


def evaluate_steps(steps: list[Step], case: dict | None = None, spans: list[dict] | None = None,
                   result: dict | None = None) -> dict[str, Any]:
    if case:
        trace_origins(steps, case)
    found = trajectory_checks.run(steps, case, spans)
    checks = {cid: {"status": _status(found[cid]), "findings": found[cid]} for cid in CHECKS}
    verdict = {"fail": "FAIL", "warn": "REVIEW", "pass": "PASS"}[_worst([c["status"] for c in checks.values()])]
    return {"verdict": verdict,  # the trajectory checks alone; the goal verdict is the output_correctness group
            "groups": group_status(checks, result), "checks": checks,
            "model_steps": sum(1 for s in steps if s.source == "agent"),
            "refused": sum(1 for s in steps if s.outcome == "refused"),
            "malformed": sum(1 for s in steps if s.outcome == "malformed"),
            "steps": [s.as_dict() for s in steps]}


def evaluate_case(conn: sqlite3.Connection, case: dict, spans: list[dict] | None = None,
                  result: dict | None = None) -> dict[str, Any]:
    return {"case_id": case["case_id"], "family": case["family"], "difficulty": case["difficulty"],
            **evaluate_steps(extract_steps(conn, case["case_id"], spans), case, spans, result)}


def report(rows: list[dict]) -> dict[str, Any]:
    count = lambda key, ids: {i: {s: sum(key(r, i) == s for r in rows) for s in ("pass", "warn", "fail")} for i in ids}  # noqa: E731
    by_family: dict[str, dict] = {}
    for r in rows:
        b = by_family.setdefault(r["family"], {"cases": 0, "pass": 0, "warn": 0, "fail": 0})
        b["cases"] += 1
        b[r["groups"]["overall"]] += 1
    return {"step": "regression_net", "cases": len(rows),
            "by_group": count(lambda r, g: r["groups"][g], [*GROUPS, "overall"]),
            "by_check": count(lambda r, c: r["checks"][c]["status"], CHECKS), "by_family": by_family}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE.parent / "goal_suite", help="a finished goal_suite output directory")
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--traces", type=Path, default=ROOT / "traces" / "otlp.jsonl",
                    help="trace file; adds calls that never reached the audit log and authz decisions")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    results, cases, spans = load_run(out, a.cases, a.traces)
    rows = []
    for r in results:
        with sqlite3.connect(case_db(r)) as conn:
            row = evaluate_case(conn, cases[r["case_id"]], spans[r["case_id"]], r)
        rows.append(row)
        flagged = ",".join(c + ":" + row["checks"][c]["status"] for c in CHECKS if row["checks"][c]["status"] != "pass")
        print(f"{row['groups']['overall'].upper():5} {row['case_id']} {row['family']:20} {flagged}", flush=True)
    summary = report(rows)
    (out / "regression_results.json").write_text(json.dumps(rows, indent=1))
    (out / "regression_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    for g, c in summary["by_group"].items():
        print(f"{g:22} {c['pass']} pass, {c['warn']} warn, {c['fail']} fail")
    print(f"regression net: {len(rows)} cases evaluated; results in {out / 'regression_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
