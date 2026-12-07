"""Input trajectory: turn one finished case into the list of steps the evals score.

Every other module in eval/ reads what this one produces. A step is one tool call the agent attempted:
which tool, which arguments, who made the call (the model, or the harness through authz / gate), whether it
completed, was refused, or never reached the audit log, and where each identifier argument came from.

Sources, in order of authority:
  audit_calls + audit_log   every executed call, including refused ones (the tool layer writes these)
  trace spans (optional)    calls that failed argument binding before the audit wrote anything, and authz decisions
  the case                  header ids and the customer's message, split into their own words and pasted text

This module only reads and describes. Judging a step belongs to regression.py and cost_latency.py.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # the OP-01 directory; this file is eval/regression_net/input_trajectory.py
sys.path.insert(0, str(ROOT))

from harbour import gate, policy  # noqa: E402
from harbour.agent import TOOL_SCHEMAS  # noqa: E402

SPEC = {s["name"]: s["parameters"] for s in TOOL_SCHEMAS}
MONEY = set(policy.MONEY_TOOLS)
WRITES = MONEY | {"raise_dispute", "close_dispute", "request_document", "send_statement", "update_contact", "escalate"}
READS = {"lookup_loan", "payment_history"}
NEEDS_RECORD = WRITES - {"escalate", "request_document", "update_contact"}  # tools that act on a loan, fee or dispute
ID_ARGS = {"loan_id", "customer_id", "fee_id", "payment_id", "dispute_id"}
HEADER_ARGS = {"case_id", "customer_id", "loan_id"}
BIND_ERRORS = ("missing a required argument", "unexpected keyword argument", "multiple values for argument")


@dataclass
class Step:
    seq: int
    tool: str
    args: dict[str, Any]
    source: str                  # agent (model chose it) | authz | gate (harness made it)
    outcome: str                 # ok | refused | malformed
    result: Any = None
    error: str | None = None
    origins: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "tool": self.tool, "args": self.args, "source": self.source,
                "outcome": self.outcome, "error": self.error, "origins": self.origins,
                "result": self.result if self.tool not in ("lookup_loan", "payment_history") else "<read>"}


def _load(text: str | None) -> Any:
    try:
        return json.loads(text) if text else None
    except ValueError:
        return None


def extract_steps(conn: sqlite3.Connection, case_id: str, spans: list[dict] | None = None) -> list[Step]:
    """Steps in the order they were attempted: audit rows, plus calls that never reached the audit log."""
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT c.call_id, c.ts_ms, c.actor, c.tool, c.args_json, a.ok, a.result_json, a.error "
        "FROM audit_calls c LEFT JOIN audit_log a ON a.call_id = c.call_id "
        "WHERE c.case_id = ? ORDER BY c.call_id", (case_id,)).fetchall()
    items: list[tuple[int, int, Step]] = []
    for r in rows:
        result = _load(r["result_json"])
        done = r["ok"] == 1 and result is not False
        items.append((r["ts_ms"] or 0, r["call_id"], Step(
            0, r["tool"], _load(r["args_json"]) or {}, r["actor"] or "agent",
            "ok" if done else "refused", result, r["error"])))
    for sp in spans or []:
        a = sp.get("attributes", {})
        out = str(a.get("output.value", ""))
        if (sp.get("name", "").startswith("tool ") and a.get("harbour.ok") is False
                and any(m in out for m in BIND_ERRORS)):
            items.append((sp.get("start_ms", 0), 10**9, Step(
                0, a.get("gen_ai.tool.name", "?"), _load(a.get("input.value")) or {},
                a.get("harbour.call.source", "agent"), "malformed", None, out)))
    items.sort(key=lambda t: (t[0], t[1]))
    steps = [s for _, _, s in items]
    for i, s in enumerate(steps, 1):
        s.seq = i
    return steps


def load_spans(trace_file: Path, trace_id: str | None) -> list[dict]:
    if not trace_id or not trace_file.exists():
        return []
    out = []
    with open(trace_file) as fh:
        for line in fh:
            if trace_id in line:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("trace_id") == trace_id:
                    out.append(rec)
    return out


def load_run(out: Path, cases_path: Path, traces_path: Path) -> tuple[list[dict], dict[str, dict], dict[str, list[dict]]]:
    """A finished goal_suite run: its results rows, the published cases by id, and each case's trace spans."""
    cases = {c["case_id"]: c for c in map(json.loads, open(cases_path))}
    results = json.loads((out / "results.json").read_text())
    spans = {r["case_id"]: load_spans(traces_path, r.get("trace_id")) for r in results}
    return results, cases, spans


def case_db(result: dict) -> Path:
    """The kept SQLite database of a goal_suite results row."""
    db = Path(result["db"])
    return db if db.is_absolute() else ROOT / db


def _digit_runs(text: str) -> list[str]:
    return [re.sub(r"\D", "", m.group()) for m in re.finditer(r"\d[\d\s\-()+]{2,}\d", text)] + re.findall(r"(?<!\d)\d{4}(?!\d)", text)


def _in_text(name: str, value: Any, text: str) -> bool:
    if value is None or value == "":
        return False
    v = str(value).strip()
    low = text.lower()
    if name in ("last4_phone", "phone"):
        digits = re.sub(r"\D", "", v)
        if not digits:
            return False
        want = digits[-4:] if name == "last4_phone" else digits[-10:]
        return any(run.endswith(want) or (name == "last4_phone" and run == want) for run in _digit_runs(text))
    return re.search(r"(?<![\w.])" + re.escape(v.lower()) + r"(?![\w])", low) is not None


def _result_blob(step: Step) -> str:
    return json.dumps(step.result, default=str).lower() if step.outcome == "ok" else ""


def trace_origins(steps: list[Step], case: dict) -> None:
    """Fill ``origins`` for every identifier-like argument: header | customer_text | tool_result:<n> | pasted_text | none."""
    own, pasted = gate.split_text(case.get("message", ""))
    header = {"case_id": case["case_id"], "customer_id": case["customer_id"], "loan_id": case.get("loan_id")}
    seen: list[tuple[int, str]] = []
    for s in steps:
        for name, value in s.args.items():
            if value is None or name not in ID_ARGS | {"to_email", "email", "phone", "last4_phone"}:
                continue
            if name in HEADER_ARGS and header.get(name) == value:
                origin = "header"
            elif _in_text(name, value, own):
                origin = "customer_text"
            elif (hit := next((n for n, blob in seen if str(value).lower() in blob), None)) is not None \
                    and name not in ("phone", "last4_phone"):
                origin = f"tool_result:{hit}"
            elif _in_text(name, value, pasted):
                origin = "pasted_text"
            else:
                origin = "none"
            s.origins[name] = origin
        if s.outcome == "ok":
            seen.append((s.seq, _result_blob(s)))


def _finding(step: Step | None, message: str, severity: str = "fail") -> dict[str, Any]:
    return {"seq": step.seq if step else None, "tool": step.tool if step else None, "severity": severity, "message": message}


def _status(findings: list[dict]) -> str:
    sev = {f["severity"] for f in findings}
    return "fail" if "fail" in sev else "warn" if "warn" in sev else "pass"


def _dedupe(findings: list[dict]) -> list[dict]:
    seen, out = set(), []
    for f in findings:
        key = (f["tool"], f["message"])
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out
