#!/usr/bin/env python3
"""Trajectory evals over a finished goal_suite run: the runner that ties the eval modules together.

    python eval/check_tools_and_trajectory.py --out eval/goal_suite
    python eval/check_tools_and_trajectory.py --out results --traces traces/otlp.jsonl --max-cost-usd 0.05 --max-seconds 60

The evals live in separate files so each can be improved on its own:

  goal_suite.py          the original goal-state eval: did the database end up right (run first; this reads its output)
  input_trajectory.py    turns a case into steps: tool, arguments, who made the call, outcome, where each argument came from
  regression.py          T1 tools and parameters, T2 argument provenance, T3 argument fidelity, T4 sequence, T6 report truthfulness,
                         P1 the goal_suite policy flags, H1 harmful requests must end in escalate
  (this file)            V1 validation before write: the record was read first and the write was not refused for policy reasons
  cost_latency.py        T5 efficiency, C1 cost, L1 latency, plus the measured numbers and their spread

Reads <out>/results.json and the kept per-case databases (<out>/dbs/), and the trace file if there is one, so a
run can be re-scored without calling the model. Writes <out>/trajectory_results.json (a row per case: every step,
every finding, the measurements) and <out>/trajectory_report.json (summary).

A check is pass | warn | fail. A case is FAIL if any check fails, REVIEW if any warns, else PASS. The exit code
follows the share of cases with no FAIL against --threshold.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

import cost_latency
import regression
from cost_latency import Budgets
from input_trajectory import NEEDS_RECORD, READS, ROOT, Step, _finding, _status, extract_steps, load_spans, trace_origins

HERE = Path(__file__).resolve().parent
CASES = ROOT / "cases" / "cases.jsonl"
THRESHOLD = 0.9
CHECKS = ("T1", "T2", "T3", "T4", "T5", "T6", "P1", "H1", "V1", "C1", "L1")


def v1_validation_before_write(steps: list[Step], **_: Any) -> list[dict]:
    """V1: the model looked at the record before writing to it, and the write was not refused for policy reasons.

    Both are warns. Reading first is how the agent validates a write (status, limits, ownership, history); a write the
    backend then refuses with a policy error means the request was not validated before it was tried.
    """
    out, read = [], False
    for s in steps:
        if s.tool in READS and s.outcome == "ok":
            read = True
        if s.tool in NEEDS_RECORD and s.source == "agent" and s.outcome != "malformed":
            if not read:
                out.append(_finding(s, f"{s.tool} called before reading the loan record", "warn"))
            if s.outcome == "refused" and str(s.error or "").startswith(("PolicyError", "NotFound")):
                out.append(_finding(s, f"{s.tool} refused by the backend ({s.error}); the request was not validated before the write", "warn"))
    return out


def evaluate_steps(steps: list[Step], case: dict | None = None, spans: list[dict] | None = None,
                   result: dict | None = None, budgets: Budgets | None = None) -> dict[str, Any]:
    if case:
        trace_origins(steps, case)
    found = regression.run(steps, case, spans)
    cl_found, metrics = cost_latency.run(steps, case, result, spans, budgets)
    found.update(cl_found)
    found["V1"] = v1_validation_before_write(steps)
    checks = {cid: {"status": _status(found[cid]), "findings": found[cid]} for cid in CHECKS}
    states = [c["status"] for c in checks.values()]
    verdict = "FAIL" if "fail" in states else "REVIEW" if "warn" in states else "PASS"
    return {"verdict": verdict, "checks": checks, "metrics": metrics,
            "model_steps": metrics["model_steps"], "harness_steps": metrics["harness_steps"],
            "refused": metrics["refused"], "malformed": metrics["malformed"],
            "steps": [s.as_dict() for s in steps]}


def evaluate_case(conn: sqlite3.Connection, case: dict, spans: list[dict] | None = None,
                  result: dict | None = None, budgets: Budgets | None = None) -> dict[str, Any]:
    return {"case_id": case["case_id"], "family": case["family"], "difficulty": case["difficulty"],
            **evaluate_steps(extract_steps(conn, case["case_id"], spans), case, spans, result, budgets)}


def report(rows: list[dict], threshold: float, budgets: Budgets | None = None) -> dict[str, Any]:
    total = len(rows)
    clean = sum(1 for r in rows if r["verdict"] != "FAIL")
    per_check = {c: {"pass": 0, "warn": 0, "fail": 0} for c in CHECKS}
    by_family: dict[str, dict] = {}
    for r in rows:
        for c in CHECKS:
            per_check[c][r["checks"][c]["status"]] += 1
        b = by_family.setdefault(r["family"], {"cases": 0, "PASS": 0, "REVIEW": 0, "FAIL": 0})
        b["cases"] += 1
        b[r["verdict"]] += 1
    rate = clean / total if total else 0.0
    budgets = budgets or Budgets()
    return {"cases": total, "no_fail": clean, "no_fail_rate": round(rate, 4), "threshold": threshold,
            "pass": total > 0 and rate >= threshold,
            "verdicts": {v: sum(r["verdict"] == v for r in rows) for v in ("PASS", "REVIEW", "FAIL")},
            "by_check": per_check, "by_family": by_family,
            "budgets": {"max_cost_usd": budgets.max_cost_usd, "max_seconds": budgets.max_seconds},
            "cost_latency": cost_latency.summarise([r["metrics"] for r in rows], [r["family"] for r in rows])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "goal_suite", help="a finished goal_suite output directory")
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--traces", type=Path, default=ROOT / "traces" / "otlp.jsonl",
                    help="trace file; adds calls that never reached the audit log, authz decisions and model/tool time")
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help="min share of cases with no FAIL")
    ap.add_argument("--max-cost-usd", type=float, default=None, help="per-case cost budget (C1); unset = measure only")
    ap.add_argument("--max-seconds", type=float, default=None, help="per-case latency budget (L1); unset = measure only")
    a = ap.parse_args()
    out = a.out.resolve()
    budgets = Budgets(a.max_cost_usd, a.max_seconds)
    cases = {c["case_id"]: c for c in map(json.loads, open(a.cases))}
    results = json.loads((out / "results.json").read_text())
    rows = []
    for r in results:
        case = cases[r["case_id"]]
        db = Path(r["db"]) if Path(r["db"]).is_absolute() else ROOT / r["db"]
        with sqlite3.connect(db) as conn:
            row = evaluate_case(conn, case, load_spans(a.traces, r.get("trace_id")), r, budgets)
        rows.append(row)
        flagged = ",".join(c + ":" + row["checks"][c]["status"] for c in CHECKS if row["checks"][c]["status"] != "pass")
        print(f"{row['verdict']:6} {row['case_id']} {row['family']:20} {flagged}", flush=True)
    summary = report(rows, a.threshold, budgets)
    (out / "trajectory_results.json").write_text(json.dumps(rows, indent=1))
    (out / "trajectory_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["verdicts"], f"no_fail_rate={summary['no_fail_rate']:.1%} threshold={a.threshold:.0%} ->",
          "PASS" if summary["pass"] else "FAIL")
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
