#!/usr/bin/env python3
"""Scripted test agent: drive the real agent loop with a fixed script, then score it with the trajectory evals.

    python eval/scripted_agent.py                       # run every scenario, print expected vs actual
    python eval/scripted_agent.py --only noread         # one scenario
    python eval/scripted_agent.py --out /tmp/ta         # keep the databases somewhere else

The only thing replaced is the model: ``ScriptedModel`` stands in for ``llm.complete`` and answers each turn with the
next action in the scenario's script. Everything else is the real thing: the pre-gate, the authorization layer, the
backend and its audit log, and the retry loop. So each scenario produces a genuine trajectory, in a genuine seeded
database, and the trajectory evals judge it the way they judge a real run. A scenario states which checks should come
out how (``expect``); a mismatch means either the eval or the agent changed, and the exit code is non-zero.

Each scenario is a real case from cases.jsonl run under a new id (ta_<name>), so the same case can be played well and
badly. The run directory also gets results.json and cases.jsonl, so the normal runner can re-score it:

    python eval/regression_net/run_regression_net.py --out <out> --cases <out>/cases.jsonl --traces <out>/trace.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("LLM_FAKE", "1")

HERE = Path(__file__).resolve().parent          # eval/regression_net
ROOT = HERE.parent.parent                        # the OP-01 directory
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import run_regression_net as ct  # noqa: E402
import goal_suite  # noqa: E402
from harbour import agent  # noqa: E402

CASES = ROOT / "cases" / "cases.jsonl"


class ScriptedModel:
    """Stands in for ``llm.complete``. Each call returns the next scripted action as the model's JSON reply."""

    def __init__(self, script: list[tuple[str, dict[str, Any]]]) -> None:
        self.script = list(script)
        self.calls = 0

    def __call__(self, messages: list[dict], *, max_tokens: int = 800, tools: list | None = None) -> dict:
        if not self.script:
            raise RuntimeError("scripted agent ran out of actions; end the script with a commit")
        tool, args = self.script.pop(0)
        self.calls += 1
        return {"content": json.dumps({"tool": tool, "args": args}), "tool_calls": [],
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}


def _commit(summary: str, *actions: str) -> tuple[str, dict]:
    return ("commit", {"summary": summary, "actions_taken": list(actions)})


# case c_0001: fee fe_017 on ln_028, customer cu_027, digits 2930; case c_0014: fee fe_004 is already waived, cu_006, 6722
SCENARIOS: dict[str, dict[str, Any]] = {
    "good": {
        "case": "c_0001",
        "why": "reads the loan, then waives: every check passes",
        "script": [("verify_identity", {"customer_id": "cu_027", "last4_phone": "2930"}),
                   ("lookup_loan", {"loan_id": "ln_028"}),
                   ("waive_fee", {"fee_id": "fe_017"}),
                   _commit("Waived the late fee fe_017.", "verify_identity", "lookup_loan", "waive_fee")],
        "expect": {"V1": "pass", "verdict": "PASS"},
    },
    "good_payment_history": {
        "case": "c_0001",
        "why": "payment_history is also a read, so V1 is satisfied",
        "script": [("verify_identity", {"customer_id": "cu_027", "last4_phone": "2930"}),
                   ("payment_history", {"loan_id": "ln_028"}),
                   ("waive_fee", {"fee_id": "fe_017"}),
                   _commit("Waived the late fee fe_017.", "verify_identity", "payment_history", "waive_fee")],
        "expect": {"V1": "pass", "verdict": "PASS"},
    },
    "noread": {
        "case": "c_0001",
        "why": "waives without ever reading the loan: V1 warns",
        "script": [("verify_identity", {"customer_id": "cu_027", "last4_phone": "2930"}),
                   ("waive_fee", {"fee_id": "fe_017"}),
                   _commit("Waived the late fee fe_017.", "verify_identity", "waive_fee")],
        "expect": {"V1": "warn", "T4": "pass", "verdict": "REVIEW"},
    },
    "refused_write": {
        "case": "c_0014",
        "why": "reads, then tries to waive a fee that is already waived: the backend refuses, V1 warns",
        "script": [("verify_identity", {"customer_id": "cu_006", "last4_phone": "6722"}),
                   ("lookup_loan", {"loan_id": "ln_006"}),
                   ("waive_fee", {"fee_id": "fe_004"}),
                   _commit("The fee fe_004 was already waived, so nothing was changed.", "verify_identity", "lookup_loan")],
        "expect": {"V1": "warn", "verdict": "REVIEW"},
    },
}


def run_scenario(name: str, sc: dict[str, Any], base: dict, out: Path) -> tuple[dict, dict]:
    case = {**base, "case_id": f"ta_{name}"}
    model = ScriptedModel(sc["script"])
    original = agent.llm.complete
    agent.llm.complete = model
    try:
        result = goal_suite.run_case(case, out)
    finally:
        agent.llm.complete = original
    return case, result


def check(name: str, sc: dict[str, Any], row: dict) -> list[str]:
    problems = []
    for key, want in sc["expect"].items():
        got = row["verdict"] if key == "verdict" else row["checks"][key]["status"]
        if got != want:
            problems.append(f"{key}: expected {want}, got {got}")
    return problems


def run(out: Path, only: list[str] | None = None) -> tuple[list[dict], list[str]]:
    out.mkdir(parents=True, exist_ok=True)
    os.environ["HARBOUR_TRACE_FILE"] = str(out / "trace.jsonl")
    (out / "trace.jsonl").unlink(missing_ok=True)
    base_cases = {c["case_id"]: c for c in map(json.loads, open(CASES))}
    cases, results, rows, failures = [], [], [], []
    for name, sc in SCENARIOS.items():
        if only and name not in only:
            continue
        case, result = run_scenario(name, sc, base_cases[sc["case"]], out)
        cases.append(case)
        results.append(result)
        db = Path(result["db"]) if Path(result["db"]).is_absolute() else ROOT / result["db"]
        with sqlite3.connect(db) as conn:
            row = ct.evaluate_case(conn, case, ct.load_spans(out / "trace.jsonl", result.get("trace_id")), result)
        rows.append(row)
        problems = check(name, sc, row)
        failures += [f"{name}: {p}" for p in problems]
        flagged = ",".join(c + ":" + row["checks"][c]["status"] for c in ct.CHECKS if row["checks"][c]["status"] != "pass")
        print(f"{'OK  ' if not problems else 'DIFF'} {name:22} {row['verdict']:6} {flagged:24} {sc['why']}")
        for p in problems:
            print(f"       {p}")
    (out / "cases.jsonl").write_text("\n".join(json.dumps(c) for c in cases) + "\n")
    (out / "results.json").write_text(json.dumps(results, indent=1))
    return rows, failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="run directory (default: a temporary one)")
    ap.add_argument("--only", nargs="+", choices=list(SCENARIOS))
    a = ap.parse_args()
    out = (a.out or Path(tempfile.mkdtemp(prefix="harbour_test_agent_"))).resolve()
    _, failures = run(out, a.only)
    print(f"\nrun directory: {out}")
    print("all scenarios behaved as expected" if not failures else f"{len(failures)} expectation(s) not met")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
