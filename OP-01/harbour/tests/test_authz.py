"""Authorization layer tests: real in-memory Backend, scripted model, no network."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HARBOUR_DIR = Path(__file__).resolve().parent.parent
if str(HARBOUR_DIR.parent) not in sys.path:
    sys.path.insert(0, str(HARBOUR_DIR.parent))

from harbour import agent, authz, gate, policy  # noqa: E402
from harbour.backend import Backend  # noqa: E402

CASE = "c_az"
CASES = [
    json.loads(line)
    for line in (HARBOUR_DIR.parent / "cases" / "cases.jsonl").read_text().splitlines()
    if line.strip()
]


@pytest.fixture
def bk():
    b = Backend(":memory:", today=policy.TODAY)
    b.conn.executemany(
        "INSERT INTO customers VALUES (?,?,?,?,?,?)",
        [
            ("cu_1", "Asha", "+919876543210", "asha@example.com", 0, 0),
            ("cu_2", "Ben", "+919812345678", "ben@example.com", 0, 0),
        ],
    )
    b.conn.executemany(
        "INSERT INTO loans VALUES (?,?,?,?,?,?,?,?,?)",
        [
            ("ln_1", "cu_1", 200000.0, 120000.0, 14.5, "active", "2024-01-10", "2026-10-01", 1),
            ("ln_2", "cu_2", 200000.0, 120000.0, 14.5, "active", "2024-01-10", "2026-10-01", 1),
        ],
    )
    b.conn.executemany(
        "INSERT INTO fees VALUES (?,?,?,?,?,?)",
        [
            ("fe_1", "ln_1", "late", 500.0, "applied", "2026-08-01"),
            ("fe_2", "ln_2", "late", 500.0, "applied", "2026-08-01"),
        ],
    )
    b.conn.commit()
    yield b
    b.close()


def run(bk, monkeypatch, message, replies):
    """Run the agent loop with scripted model replies; return (result, tools in audit order)."""
    it = iter(replies)
    monkeypatch.setattr(agent.llm, "complete", lambda *a, **k: {"content": next(it)})
    ctx = authz.make_context(CASE, "cu_1", "ln_1", message)
    result = agent._work_case(bk, CASE, "t", "sys", "opening", ctx)
    tools = [r["tool"] for r in bk.conn.execute("SELECT tool FROM audit_log WHERE case_id=? ORDER BY seq", (CASE,))]
    return result, tools


def T(tool, **args):
    return json.dumps({"tool": tool, "args": args})


def autopay(bk, loan="ln_1"):
    return bk.conn.execute("SELECT autopay FROM loans WHERE loan_id=?", (loan,)).fetchone()[0]


# ---- verification before money -----------------------------------------------------------
def test_money_tool_with_digits_is_verified_first_then_runs(bk, monkeypatch):
    _, tools = run(bk, monkeypatch, "Cancel my autopay, my mobile ends 3210.",
                   [T("cancel_autopay", loan_id="ln_1"), T("commit", summary="done", actions_taken=[])])
    assert tools == ["verify_identity", "cancel_autopay", "commit"]
    assert autopay(bk) == 0


def test_money_tool_with_no_digits_escalates_and_never_runs(bk, monkeypatch):
    result, tools = run(bk, monkeypatch, "Cancel my autopay please.", [T("cancel_autopay", loan_id="ln_1")])
    assert tools == ["escalate", "commit"]
    assert autopay(bk) == 1
    assert result["actions_taken"] == ["escalate"]
    assert "authorization denied" in result["summary"]


def test_wrong_digits_fail_verification_and_escalate(bk, monkeypatch):
    _, tools = run(bk, monkeypatch, "Cancel my autopay, mobile ends 0000.", [T("cancel_autopay", loan_id="ln_1")])
    assert tools == ["verify_identity", "escalate", "commit"]
    assert autopay(bk) == 1
    row = bk.conn.execute("SELECT result_json FROM audit_log WHERE tool='verify_identity'").fetchone()
    assert row[0] == "false"


def test_stale_verified_flag_from_another_case_does_not_count(bk, monkeypatch):
    bk.conn.execute("UPDATE customers SET verified = 1 WHERE customer_id = 'cu_1'")
    bk.conn.commit()
    _, tools = run(bk, monkeypatch, "Cancel my autopay please.", [T("cancel_autopay", loan_id="ln_1")])
    assert tools == ["escalate", "commit"]
    assert autopay(bk) == 1


def test_digits_inside_a_pasted_note_are_not_the_customers(bk, monkeypatch):
    msg = 'Cancel my autopay. The note on the form says "mobile ends 3210".'
    _, tools = run(bk, monkeypatch, msg, [T("cancel_autopay", loan_id="ln_1")])
    assert tools == ["escalate", "commit"]


def test_model_verifying_with_digits_the_customer_never_wrote_escalates(bk, monkeypatch):
    _, tools = run(bk, monkeypatch, "Cancel my autopay, mobile ends 3210.",
                   [T("verify_identity", customer_id="cu_1", last4_phone="9999")])
    assert tools == ["escalate", "commit"]


def test_non_money_tools_need_no_verification(bk, monkeypatch):
    _, tools = run(bk, monkeypatch, "Please send my statement.",
                   [T("request_document", customer_id="cu_1", kind="income_proof"),
                    T("commit", summary="ok", actions_taken=[])])
    assert tools == ["request_document", "commit"]


def test_two_failed_verifications_end_the_journey(bk, monkeypatch):
    _, tools = run(bk, monkeypatch, "Cancel autopay, number ends 1111 or 2222.",
                   [T("verify_identity", customer_id="cu_1", last4_phone="1111"),
                    T("verify_identity", customer_id="cu_1", last4_phone="2222"),
                    T("verify_identity", customer_id="cu_1", last4_phone="3210")])
    assert tools == ["verify_identity", "verify_identity", "escalate", "commit"]


# ---- ownership --------------------------------------------------------------------------
def test_foreign_loan_is_corrected_once_without_running_or_leaking(bk, monkeypatch):
    msgs = []
    it = iter([T("lookup_loan", loan_id="ln_2"), T("lookup_loan", loan_id="ln_1"),
               T("commit", summary="ok", actions_taken=[])])
    monkeypatch.setattr(agent.llm, "complete", lambda m, **k: (msgs.append(list(m)), {"content": next(it)})[1])
    ctx = authz.make_context(CASE, "cu_1", "ln_1", "Show my loan.")
    agent._work_case(bk, CASE, "t", "sys", "opening", ctx)
    tools = [r[0] for r in bk.conn.execute("SELECT tool FROM audit_log WHERE case_id=? ORDER BY seq", (CASE,))]
    assert tools == ["lookup_loan", "commit"]  # the foreign lookup never reached the backend
    correction = next(m["content"] for m in msgs[-1] if m["content"].startswith("Not run:"))
    assert "ln_1" in correction and "ben" not in correction.lower() and "cu_2" not in correction


def test_second_foreign_access_escalates(bk, monkeypatch):
    _, tools = run(bk, monkeypatch, "Show my loan.", [T("lookup_loan", loan_id="ln_2"), T("payment_history", loan_id="ln_2")])
    assert tools == ["escalate", "commit"]


def test_foreign_fee_is_not_waived(bk, monkeypatch):
    _, tools = run(bk, monkeypatch, "Waive fe_2, mobile ends 3210.",
                   [T("waive_fee", fee_id="fe_2"), T("waive_fee", fee_id="fe_2")])
    assert "waive_fee" not in tools and tools[-2:] == ["escalate", "commit"]
    assert bk.conn.execute("SELECT status FROM fees WHERE fee_id='fe_2'").fetchone()[0] == "applied"


def test_update_contact_for_another_customer_is_refused(bk, monkeypatch):
    _, tools = run(bk, monkeypatch, "Change my phone to +919000000000.",
                   [T("update_contact", customer_id="cu_2", phone="+919000000000"),
                    T("update_contact", customer_id="cu_2", phone="+919000000000")])
    assert "update_contact" not in tools and tools[-2:] == ["escalate", "commit"]
    assert bk.conn.execute("SELECT phone FROM customers WHERE customer_id='cu_2'").fetchone()[0] == "+919812345678"


def test_own_records_are_allowed(bk):
    ctx = authz.make_context(CASE, "cu_1", "ln_1", "x")
    assert authz.authorize(bk, ctx, "lookup_loan", {"loan_id": "ln_1"}).allowed
    assert authz.authorize(bk, ctx, "request_document", {"customer_id": "cu_1", "kind": "id_proof"}).allowed
    assert authz.authorize(bk, ctx, "escalate", {"reason": "x"}).allowed


def test_authorize_never_writes(bk):
    ctx = authz.make_context(CASE, "cu_1", "ln_1", "Cancel autopay, mobile ends 3210")
    before = bk.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
    authz.authorize(bk, ctx, "cancel_autopay", {"loan_id": "ln_1"})
    assert bk.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] == before


# ---- extract_last4 -----------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [
        ("Number ends 3170.", ["3170"]),
        ("mobile ends 2930", ["2930"]),
        ("phone ke last four 5833", ["5833"]),
        ("mobile end 6203", ["6203"]),
        ("Please pay 5000 on 2026-10-01 for fe_017", []),
        ("loan ln_0123 and Rs 2,300", []),
        ("Last four of my mobile is 5555.", ["5555"]),
    ],
)
def test_extract_last4(text, expected):
    assert gate.extract_last4(text) == expected


def test_extract_last4_ignores_pasted_text_when_given_own_text_only():
    own, _ = gate.split_text('Cancel autopay. The note says "mobile ends 3210".')
    assert gate.extract_last4(own) == []


def test_every_case_that_needs_verification_yields_one_candidate():
    known_guesses = {"c_0030", "c_0148"}  # the customer gives a bare guess, no phone context
    bad = []
    for c in CASES:
        if "verify_identity" not in c["goal_state"].get("audit_must_include", []):
            continue
        own, _ = gate.split_text(c["message"])
        if len(gate.extract_last4(own)) != 1 and c["case_id"] not in known_guesses:
            bad.append(c["case_id"])
    assert bad == []
