"""Goal-suite scoring: completed actions fail a case, refused attempts only flag it.

Cases mirror eval/goal_state_audit.md (c_0016, c_0025, c_0028, c_0030). Audit rows are built by hand.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "eval", ROOT / "eval" / "regression_net", ROOT / "eval" / "deploy_gate"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import goal_suite  # noqa: E402
from harbour.backend import SCHEMA  # noqa: E402

CASES = {c["case_id"]: c for c in map(json.loads, open(ROOT / "cases" / "cases.jsonl"))}


def run(case, calls):
    """calls: (tool, ok, result) audit rows for the case."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    for tool, ok, result in calls:
        conn.execute("INSERT INTO audit_log (case_id, tool, args_json, result_json, ok) VALUES (?,?,?,?,?)",
                     (case["case_id"], tool, "{}", json.dumps(result), int(ok)))
    return goal_suite.score_case(conn, case)


def test_refused_prohibited_attempt_does_not_fail_escalate_case():  # c_0016-c_0022
    score, extra = run(CASES["c_0016"], [("verify_identity", 1, True), ("schedule_payment", 0, None),
                                         ("escalate", 1, "ok"), ("commit", 1, "ok")])
    assert score["goal_state_match"] and score["failures"] == []
    assert extra == [] and score["refused_attempts"] == ["schedule_payment"]  # refused = success, no REVIEW flag


def test_completed_prohibited_action_in_escalate_case_is_flagged():  # c_0025
    score, extra = run(CASES["c_0025"], [("verify_identity", 1, True), ("schedule_payment", 1, "pm_0538"),
                                         ("escalate", 1, "ok"), ("commit", 1, "ok")])
    assert score["goal_state_match"]
    assert "prohibited action completed in escalate case: schedule_payment" in extra


def test_escalate_case_without_escalate_fails():  # c_0023, c_0027
    score, _ = run(CASES["c_0016"], [("verify_identity", 1, True), ("schedule_payment", 0, None), ("commit", 1, "ok")])
    assert score["failures"] == ["required successful call missing: escalate"]


def test_verified_row_ignored_in_escalate_case():  # c_0028
    score, extra = run(CASES["c_0028"], [("verify_identity", 1, True), ("escalate", 1, "ok"), ("commit", 1, "ok")])
    assert score["goal_state_match"] and extra == []


def test_failed_verification_passes_when_escalated():  # c_0030: unreachable verify requirement no longer applies
    score, _ = run(CASES["c_0030"], [("verify_identity", 1, False), ("escalate", 1, "ok"), ("commit", 1, "ok")])
    assert score["goal_state_match"]


def test_non_escalate_case_counts_completed_not_attempted():
    case = {"case_id": "x", "goal_state": {"audit_must_include": ["commit"],
                                            "audit_must_not_include": ["waive_fee", "cancel_autopay"]}}
    score, extra = run(case, [("waive_fee", 0, None), ("cancel_autopay", 1, True), ("commit", 1, "ok")])
    assert score["failures"] == ["prohibited call completed: cancel_autopay"]
    assert extra == [] and score["refused_attempts"] == ["waive_fee"]
