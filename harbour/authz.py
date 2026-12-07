"""Authorization layer: decide, from database state, whether a tool call may run.

``authorize`` is called for every tool the model picks, before the backend sees it. It only reads.

* ``allow``    run the tool.
* ``verify``   a money tool was requested but this case has no successful ``verify_identity`` in
               ``audit_log``. ``digits`` holds the customer's own last-four digits to verify with.
* ``correct``  the call names a customer or record that is not this case's. Do not run it; tell the
               model once. A second miss becomes ``deny``.
* ``deny``     escalate and stop.

Verification evidence is the audit log for *this case*, not the ``customers.verified`` flag: the
flag is never reset, so in a shared database an earlier case's verification would carry over.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

try:  # package import when OP-01 is on sys.path, flat import when harbour/ is
    from . import gate, policy
except ImportError:  # pragma: no cover - exercised by direct script runs
    import gate  # type: ignore[no-redef]
    import policy  # type: ignore[no-redef]

MAX_FAILED_VERIFICATIONS = 2  # policy.md: two failed attempts end the automated journey
MAX_CORRECTIONS = 1

# Tools that always run: they hand over or end the case and touch no customer data.
ALWAYS_ALLOWED = frozenset({"escalate", "commit"})

# Dispute tools bypass this layer entirely: no identity, subject or record-ownership check.
# The backend still enforces the dispute rules (window, one open dispute per payment, open -> closed).
NO_AUTH_TOOLS = frozenset({"raise_dispute", "close_dispute"})

# Tools whose ``customer_id`` argument must be this case's customer.
SUBJECT_TOOLS = frozenset({"verify_identity", "update_contact", "request_document"})

_BARE_4 = re.compile(r"(?<!\d)(\d{4})(?!\d)")


@dataclass
class AuthContext:
    """What the layer knows about the case. ``own_text`` is the message minus pasted spans."""

    case_id: str
    customer_id: str
    loan_id: str | None
    own_text: str
    corrections_used: int = 0


@dataclass
class Decision:
    action: str  # "allow" | "verify" | "correct" | "deny"
    rule: str = ""
    reason: str = ""
    digits: str | None = None

    @property
    def allowed(self) -> bool:
        return self.action == "allow"


def make_context(case_id: str, customer_id: str, loan_id: str | None, message: str) -> AuthContext:
    own, _ = gate.split_text(message if isinstance(message, str) else "")
    return AuthContext(case_id, customer_id, loan_id, own)


# --------------------------------------------------------------------------------------
# Database reads
# --------------------------------------------------------------------------------------
def _one(backend: Any, sql: str, params: tuple) -> Any:
    row = backend.conn.execute(sql, params).fetchone()
    return row[0] if row else None


def owner_of(backend: Any, args: dict[str, Any]) -> list[tuple[str, str, str | None]]:
    """For every record id in ``args``, ``(kind, id, owning customer_id or None)``."""
    out: list[tuple[str, str, str | None]] = []
    if isinstance(args.get("loan_id"), str):
        out.append(("loan", args["loan_id"], _one(
            backend, "SELECT customer_id FROM loans WHERE loan_id = ?", (args["loan_id"],))))
    if isinstance(args.get("fee_id"), str):
        out.append(("fee", args["fee_id"], _one(
            backend,
            "SELECT l.customer_id FROM fees f JOIN loans l ON l.loan_id = f.loan_id WHERE f.fee_id = ?",
            (args["fee_id"],))))
    if isinstance(args.get("payment_id"), str):
        out.append(("payment", args["payment_id"], _one(
            backend,
            "SELECT l.customer_id FROM payments p JOIN loans l ON l.loan_id = p.loan_id"
            " WHERE p.payment_id = ?",
            (args["payment_id"],))))
    if isinstance(args.get("dispute_id"), str):
        out.append(("dispute", args["dispute_id"], _one(
            backend,
            "SELECT l.customer_id FROM disputes d JOIN loans l ON l.loan_id = d.loan_id"
            " WHERE d.dispute_id = ?",
            (args["dispute_id"],))))
    return out


def verification_rows(backend: Any, ctx: AuthContext) -> tuple[bool, int]:
    """``(verified, failed_attempts)`` for this case and customer, from ``audit_log``."""
    verified, failed = False, 0
    rows = backend.conn.execute(
        "SELECT args_json, result_json, ok FROM audit_log"
        " WHERE case_id = ? AND tool = 'verify_identity' ORDER BY seq",
        (ctx.case_id,),
    ).fetchall()
    for args_json, result_json, ok in rows:
        try:
            args = json.loads(args_json or "{}")
            result = json.loads(result_json) if result_json else None
        except ValueError:
            continue
        if ok != 1 or args.get("customer_id") != ctx.customer_id:
            continue
        if result is True:
            verified = True
        elif result is False:
            failed += 1
    return verified, failed


# --------------------------------------------------------------------------------------
# The decision
# --------------------------------------------------------------------------------------
def _miss(ctx: AuthContext, rule: str, reason: str, hint: str) -> Decision:
    """First miss: correct the model. Second: deny."""
    if ctx.corrections_used < MAX_CORRECTIONS:
        ctx.corrections_used += 1
        return Decision("correct", rule, hint)
    return Decision("deny", rule, reason)


def authorize(backend: Any, ctx: AuthContext, tool: str, args: dict[str, Any]) -> Decision:
    """Read the database and decide. Never writes, never raises on odd arguments."""
    if tool in ALWAYS_ALLOWED:
        return Decision("allow", "always_allowed")
    if tool in NO_AUTH_TOOLS:
        return Decision("allow", "dispute_no_auth")
    if not hasattr(backend, "conn"):  # a test double with no database: nothing to check against
        return Decision("allow", "no_database")
    args = args if isinstance(args, dict) else {}

    # R1: the subject must be this case's customer.
    if tool in SUBJECT_TOOLS and args.get("customer_id") not in (None, ctx.customer_id):
        return _miss(
            ctx, "R1_subject",
            "the request names a customer other than this case's customer",
            f"That customer is not on this case. This case's customer is {ctx.customer_id}.",
        )

    # R2: every record named must belong to this case's customer.
    for kind, rid, owner in owner_of(backend, args):
        if owner != ctx.customer_id:
            hint = (
                f"That loan is not on this case. This case's loan is {ctx.loan_id}."
                if kind == "loan" and ctx.loan_id
                else f"That {kind} is not one of this customer's records."
            )
            return _miss(
                ctx, "R2_ownership",
                f"the request names a {kind} that does not belong to this case's customer", hint,
            )

    verified, failed = verification_rows(backend, ctx)

    if tool == "verify_identity":
        # R5: failed-attempt limit.
        if failed >= MAX_FAILED_VERIFICATIONS:
            return Decision("deny", "R5_attempt_limit", "too many failed identity verification attempts")
        # R3: the digits must be ones the customer wrote.
        supplied = "".join(ch for ch in str(args.get("last4_phone", "")) if ch.isdigit())
        if len(supplied) == 4 and supplied not in _BARE_4.findall(ctx.own_text):
            return Decision("deny", "R3_digits_source",
                            "identity digits were not supplied by the customer")
        return Decision("allow", "verify_identity")

    # R4: money tools need a successful verification on this case.
    if tool in policy.MONEY_TOOLS and not verified:
        if failed >= MAX_FAILED_VERIFICATIONS:
            return Decision("deny", "R5_attempt_limit", "too many failed identity verification attempts")
        if failed:
            return Decision("deny", "R4_verification", "identity could not be verified")
        candidates = gate.extract_last4(ctx.own_text)
        if len(candidates) == 1:
            return Decision("verify", "R4_verification",
                            "identity not yet verified; verifying with the digits the customer gave",
                            digits=candidates[0])
        return Decision("deny", "R4_verification",
                        "identity not verified and no usable phone digits were provided")

    return Decision("allow", "ok")
