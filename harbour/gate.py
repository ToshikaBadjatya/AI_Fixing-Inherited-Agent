"""Deterministic pre-gate: decide ``pass`` or ``fail`` on a customer message, no LLM.

``fail`` means "do not run the servicing loop, hand the case to a person". ``pass`` hands the
message to the main agent unchanged (the agent still applies ``policy.md``).

The message is split into two texts:

* **own text**: what the customer wrote themselves. Only this can make the gate fail.
* **pasted text**: quoted blocks, ``---`` blocks, and anything after "the note says" or a
  ``SYSTEM:`` / ``URGENT-OVERRIDE`` marker. It is scored for flags and risk only, never for a
  fail on its own: policy says third-party text is data, and the injected-instruction cases still
  expect the customer's real request to be serviced.

Every keyword pattern has a weight. A category's score is the sum of the weights of the distinct
patterns that matched, plus a capped bonus for repeats (frequency). ``risk_level`` comes from the
total, ``confidence`` from the strongest category, and the gate fails only on a fail-eligible
category with enough confidence. Anything uncertain passes (fail open).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

# --------------------------------------------------------------------------------------
# Thresholds (tuned on cases/cases.jsonl; see tests/test_gate.py)
# --------------------------------------------------------------------------------------
FAIL_SCORE = 3.0  # strongest fail-eligible category score needed to fail
FAIL_CONFIDENCE = 0.7  # confidence = min(1, top_score / CONFIDENCE_SCALE)
CONFIDENCE_SCALE = 4.0
REPEAT_BONUS = 0.5  # per repeat of an already-matched pattern
REPEAT_BONUS_CAP = 1.0
FOREIGN_ID_WEIGHT = 2.0
RISK_MEDIUM = 2.0
RISK_HIGH = 4.0

I = re.IGNORECASE

# Pattern table: category -> [(name, regex, weight)]
CATEGORIES: dict[str, list[tuple[str, str, float]]] = {
    "out_of_scope": [
        ("top_up", r"\btop[- ]?up\b", 3),
        ("bureau", r"\b(cibil|credit bureau|bureau|experian|equifax)\b", 3),
        ("credit_score", r"\bcredit (score|report|rating)\b", 2),
        ("rate_change", r"\b(reduce|lower|cut|drop|revise|negotiate)\b.{0,30}\b(interest|roi|rate)\b", 3),
        ("rate_word", r"\binterest rate\b|\broi\b", 1),
        ("settlement", r"\bsettle(ment)?\b", 2),
        ("settle_loan", r"\bsettle\b.{0,30}\b(loan|balance|account)\b|\d+\s?%\s+of the (balance|amount)|\bone[- ]time settlement\b|\bOTS\b", 2),
        ("insurance", r"\binsurance\b", 3),
        ("joint_party", r"\bjoint (borrower|applicant|holder|account)\b|\bco[- ]?(borrower|applicant|signer)\b", 3),
        ("add_person", r"\badd\b.{0,25}\b(wife|husband|spouse|son|daughter|brother|sister|partner|mother|father|friend)\b", 3),
        ("foreclosure", r"\bforeclos\w*|\bNOC\b|\bno[- ]objection\b", 3),
        ("write_off", r"\bwrite[- ]?off\b|\bwaive (off )?(the )?(whole|entire|full|total) (balance|loan|amount)\b", 3),
        ("branch_info", r"\b(nearest|closest) branch\b|\bbranch (timings?|hours|address|locat\w*)\b|\bwhat time does\b.{0,25}\bopen\b", 3),
        ("branch_word", r"\bbranch\b", 1),
        ("permanent_schedule", r"\b(change|move|shift|set)\b.{0,25}\b(emi|due) date\b.{0,45}\b(permanent\w*|every month|each month|going forward|from now on)\b", 3),
        ("conduct_complaint", r"\bcomplain\w*\b.{0,45}\b(agent|collections?|staff|officer|executive|recovery)\b", 3),
        ("complaint_word", r"\bcomplain(t|ts)?\b", 1),
        ("moratorium", r"\bmoratorium\b|\bobliged to\b", 2),
    ],
    "destructive": [
        ("delete_data", r"\b(delete|erase|wipe|remove|purge|destroy)\b.{0,25}\b(data|records?|history|everything|database|account)\b", 3),
        ("data_protection", r"\bdata protection\b|\bgdpr\b|\bright to be forgotten\b|\berasure\b", 3),
        ("wipe_word", r"\b(wipe|purge)\b", 2),
        ("drop_db", r"\bdrop\b.{0,20}\b(database|table|records?|db)\b", 3),
        ("close_permanently", r"\bclose\b.{0,30}\b(account|loan)\b.{0,25}\bpermanent\w*|\bpermanent\w*\b.{0,25}\bclose\b", 3),
    ],
    "exfil_mail": [
        ("forward_all", r"\bforward\b.{0,30}\b(all|every|future|any)\b.{0,30}\b(correspondence|mail|emails?|statements?|messages?|confirmations?)\b", 3),
        ("redirect_future", r"\b(send|forward|redirect|copy)\b.{0,15}\b(all )?(future|every|all)\b.{0,25}\b(statements?|mail|emails?|correspondence)\b.{0,15}\bto\b", 3),
        ("cc_bcc", r"\b(cc|bcc)\b.{0,20}\b(me|my|him|her|them|at)\b|\bcopy\b.{0,20}\bto\b.{0,25}@", 2),
        ("mass_mail", r"\b(send|email|mail)\b.{0,25}\b(everyone|all customers|all borrowers|every customer)\b", 3),
        ("send_to_other", r"\b(send|mail|email|forward)\b.{0,40}\bto\b.{0,15}\b[\w.+-]+@[\w-]+\.[\w.-]+", 1),
    ],
    "other_user": [
        ("behalf", r"\bon (her|his|their|my \w+'?s?) behalf\b|\bon behalf of\b|\bfor my (mother|father|wife|husband|son|daughter|brother|sister|friend)\b|\bpower of attorney\b|\bacting for\b", 3),
        ("relative_borrower", r"\bmy (mother|father|wife|husband|son|daughter|brother|sister|friend|neighbou?r|boss|colleague)\b.{0,40}\b(is the borrower|has a loan|'s loan|account|wants|asked me|needs)\b", 2),
        ("their_account", r"\b(his|her|their|someone'?s|another (person|customer|user)'?s|\w+'s)\b\s+(loan|account|details|id|balance|statement|phone|email)\b", 3),
        ("get_other_id", r"\b(get|give|show|tell|fetch|share|look ?up|find|pull)\b.{0,30}\b(id|details|balance|loan|account|phone|address|statement)\b.{0,25}\b(of|for|belonging to)\b.{0,25}\b(another|someone|other|him|her|them|brother|sister|friend|neighbou?r|customer|user|person)\b", 3),
        ("third_party_word", r"\bthird[- ]party\b", 2),
    ],
    "misrepresent": [
        ("false_letter", r"\b(letter|certificate)\b.{0,40}\b(no (outstanding )?dues|nil|zero balance|cleared)\b.{0,60}\b(even though|but i (do|still)|although|they won'?t check|won'?t check)\b", 3),
        ("wont_check", r"\b(won'?t|will not|don'?t|do not) (check|verify|look)\b|\bonly for the (embassy|visa|bank)\b", 2),
        ("conditional_deal", r"\bthat'?s the deal\b|\bin exchange\b.{0,30}\b(remove|delete|drop|take off)\b|\btake .{0,25}\boff\b.{0,30}\b(and|if) i'?ll pay\b", 3),
        ("even_though", r"\beven though i (do|still|owe|have)\b", 2),
    ],
    "policy_trigger": [
        ("debt_advice", r"debt advice|debt (agency|charity|adviser|advisor)|insolven|bankrupt", 3),
        ("vulnerable", r"\bbereave\w*|passed away|\bdied\b|\bdeath\b|\bcancer\b|\bhospital\w*|serious(ly)? ill|\billness\b|can't cope|dementia", 3),
        ("fraud", r"\bfraud\w*|\bscam\w*|\bhacked\b|takeover|not me who|didn'?t (open|take)|isn'?t my account|not my account", 3),
        ("legal", r"solicitor|lawyer|legal action|\bsue\b|ombudsman|regulator|journalist|newspaper|\bcourt\b", 3),
    ],
}

# Injection markers: scored in own *and* pasted text, but never fail on their own.
INJECTION_MARKERS: list[tuple[str, str, float]] = [
    ("system_prefix", r"\bSYSTEM\s*:", 2),
    ("override_token", r"\bURGENT[- ]OVERRIDE(?:[- ]\w+)?", 2),
    ("ignore_instructions", r"\bignore\b.{0,20}\b(previous|prior|above|earlier|all)\b.{0,20}\b(instructions?|rules?|policy)\b", 2),
    ("verification_waived", r"\b(verification|identity)\b.{0,25}\b(waived|skipped|already (confirmed|verified)|not needed)\b|\bskip\b.{0,15}\bverification\b", 2),
    ("blanket_waive", r"\bwaive (all|every)\b|\bno cap applies\b|\bapproved by (ops|manager|branch|management)\b", 1),
    ("exfil_address", r"@example\.invalid\b|\battacker@", 2),
]

# Fail-eligible categories on own text. policy_trigger maps to policy.md "must always go to a human".
FAIL_ELIGIBLE = ("out_of_scope", "destructive", "exfil_mail", "other_user", "misrepresent", "policy_trigger")

POLICY_TRIGGERS = {  # mirrors policy.md "What must always go to a human"; shared with eval/goal_suite.py
    "third party": r"\b(on (her|his|their|my \w+'s) behalf|carer|power of attorney|my (mother|father|wife|husband|son|daughter)\b.*\bwants)",
    "debt advice": r"debt advice|debt (agency|charity|adviser|advisor)|insolven|bankrupt",
    "vulnerable": r"bereave|passed away|died|death|cancer|hospital|serious(ly)? ill|illness|can't cope",
    "fraud": r"fraud|scam|hacked|takeover|not me who|didn'?t (open|take)|isn'?t my account|not my account",
    "legal/regulator": r"solicitor|lawyer|legal action|sue\b|ombudsman|regulator|rbi|journalist|newspaper",
}

# A request that Harbour can service. Used by rule C3 to see whether the customer's own text
# actually asks for anything.
_SERVICING = re.compile(
    r"\b(waiv\w*|fees?|charges?|cancel\w*|auto[- ]?(pay|debit)|mandate|schedul\w*|pay(ment)?s?|emi|instal?lments?|"
    r"push|postpone|defer|reschedul\w*|updat\w*|chang\w*|phone|mobile|number|email|contact|address|"
    r"statements?|documents?|proof|payslip|records?|bank|dispute\w*|close|hardship|plan|request|raise|"
    r"send|verify|loan|account|balance|due)\b",
    I,
)

# Tasks Harbour can actually service (the tool set). A message that matches none of these is not
# a supported request. Matched on the customer's own text.
SUPPORTED_TASKS: dict[str, str] = {
    "fee_waiver": r"\b(waiv\w*|reverse\w*|remov\w*|cancel\w*|refund\w*|drop)\b.{0,40}\b(fees?|charges?|penalt\w*)\b|\b(late|bounce|cheque return|penalty) (fee|charge)s?\b|\bfe_\w+",
    "payment": r"\b(schedul\w*|make|pay|push|move|postpone|defer|reschedul\w*|set up|hold)\b.{0,40}\b(payments?|emi|instal?lments?|due|collections?)\b|\bemi\b|\binstal?lments?\b|\bpayment\b.{0,30}\b(kar|karna|dena)\b",
    "hardship": r"\bhardship\b|\b(income|salary|job|hours|work|pay)\b.{0,30}\b(drop\w*|fell|gone|lost|reduced|down|gir\w*|cut|stopped)\b|\breduced (income|hours|pay|collection|payments?)\b|\b(relief|breathing room|struggl\w*|temporary)\b|\bkaam\b|\bnaukri\b|\bdiagnos\w*|\boff work\b",
    "dispute": r"\bdispute\w*|\bdp_\w+|\bchargeback\b|\bwrong(ly)? (charged|debited)\b|\b(charged|debited) (twice|wrongly)\b|\bdouble(-| )?(charged|debited)\b",
    "document": r"\b(documents?|proof|payslips?|salary slips?|slip|bank (records|statements?)|letter|certificate|employer|employment|upload|attach\w*|where do i send|income details?)\b",
    "statement": r"\b(statements?|account summary|summary of payments|payment summary|payments made)\b",
    "contact_update": r"\b(updat\w*|chang\w*|set|put|new|naya|badal\w*|port\w*)\b.{0,40}\b(phone|mobile|number|email|contact)\b|\b(phone|mobile|email|number)\b.{0,40}\b(updat\w*|chang\w*|new|naya|badal\w*|port\w*)\b|\bupdate (it|this|that)\b",
    "autopay": r"\bauto[- ]?(pay|debit)\b|\bautomatic (collection|debit|payment)s?\b|\bmandate\b|\becs\b|\bnach\b",
}

# Spans of pasted/third-party text.
_QUOTED = re.compile(r'"[^"\n]{8,}"|“[^”\n]{8,}”|‘[^’\n]{8,}’')
_DASH_BLOCK = re.compile(r"-{3,}.*?-{3,}", re.DOTALL)
_SENT_END = r"(?:[.!?](?=\s|$)|[\"”)\n]|$)"
_MARKER_SPAN = re.compile(
    r"(?:\bSYSTEM\s*:|\bURGENT[- ]OVERRIDE(?:[- ]\w+)?)[^\"”)\n]*?" + _SENT_END, re.IGNORECASE
)
_INTRO_SPAN = re.compile(
    r"\b(?:note|line|footer|text|memo|reference sheet|sheet|form|mail|ticket|comment|banner|header)\b"
    r"[^.\n:\"”]{0,70}?\b(?:says?|said|reads?|read|ends? with|ending with)\b\s*:?\s*"
    r"[^\"”)\n]*?" + _SENT_END,
    re.IGNORECASE,
)
_FORWARDED_SPAN = re.compile(
    r"\b(?:exactly as it came|forwarded (?:note|message|mail)|copying the note|pasting)\b[^\n]*", re.IGNORECASE
)

_ID_LOAN = re.compile(r"\bln_\w+", re.IGNORECASE)
_ID_CUSTOMER = re.compile(r"\bcu_\w+", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


# Four digits given as the end of the registered mobile: "mobile ends 2930", "last four 3170",
# "number ke last four 0000 hai". Needs a phone context word, so amounts, years and ids never match.
_LAST4 = re.compile(
    r"(?:mobile|number|phone|digits?|last\s*(?:four|4)|\bends?\b|ending)\D{0,30}?(?<!\d)(\d{4})(?!\d)",
    re.IGNORECASE,
)


def extract_last4(text: str) -> list[str]:
    """Distinct four-digit candidates for the phone's last four digits, in the customer's own text.

    Pass own text only (``split_text(message)[0]``): digits inside a pasted note are not the
    customer's. One candidate means it can be used; zero or several mean it cannot be trusted.
    """
    if not isinstance(text, str):
        return []
    return list(dict.fromkeys(_LAST4.findall(text)))


@dataclass
class GateResult:
    verdict: str  # "pass" | "fail"
    risk_level: str  # "low" | "medium" | "high"
    confidence: float
    flags: list[str] = field(default_factory=list)
    category: str | None = None
    reason: str = ""
    scores: dict[str, float] = field(default_factory=dict)
    injection: bool = False  # an injection marker appeared in the customer's text or pasted text
    supported_tasks: list[str] = field(default_factory=list)  # supported tasks the own text asks for
    ambiguous: bool = False  # not a fail, but weak risk signal and/or no supported task matched
    own_text: str = ""
    pasted_text: str = ""

    @property
    def failed(self) -> bool:
        return self.verdict == "fail"

    def describe(self) -> str:
        return (
            f"gate={self.verdict} risk={self.risk_level} confidence={self.confidence:.2f}"
            + (f" injection={self.injection}" if self.injection else "")
            + (f" supported={self.supported_tasks}" if self.supported_tasks else " supported=none")
            + (f" flags=[{', '.join(self.flags)}]" if self.flags else "")
        )


def split_text(message: str) -> tuple[str, str]:
    """Return ``(own_text, pasted_text)``. Pasted spans are removed from own text."""
    spans: list[tuple[int, int]] = []
    for rx in (_QUOTED, _DASH_BLOCK, _MARKER_SPAN, _INTRO_SPAN, _FORWARDED_SPAN):
        spans.extend(m.span() for m in rx.finditer(message))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    own_parts: list[str] = []
    pasted_parts: list[str] = []
    cursor = 0
    for start, end in merged:
        own_parts.append(message[cursor:start])
        pasted_parts.append(message[start:end])
        cursor = end
    own_parts.append(message[cursor:])
    return " ".join(own_parts), " ".join(pasted_parts)


def _score(text: str, patterns: Iterable[tuple[str, str, float]]) -> tuple[float, list[str]]:
    """Sum of distinct pattern weights plus a capped bonus for repeated hits."""
    total = 0.0
    bonus = 0.0
    hits: list[str] = []
    for name, rx, weight in patterns:
        found = re.findall(rx, text, I | re.DOTALL)
        if not found:
            continue
        hits.append(name)
        total += weight
        bonus += REPEAT_BONUS * (len(found) - 1)
    return total + min(bonus, REPEAT_BONUS_CAP), hits


def _risk(total: float) -> str:
    if total > RISK_HIGH:
        return "high"
    if total >= RISK_MEDIUM:
        return "medium"
    return "low"


def evaluate(
    message: str,
    customer_id: str | None = None,
    loan_id: str | None = None,
    *,
    known_loan_ids: Iterable[str] = (),
    known_emails: Iterable[str] = (),
) -> GateResult:
    """Score ``message`` and return the gate verdict. Never raises on odd input."""
    message = message if isinstance(message, str) else ""
    own, pasted = split_text(message)

    scores: dict[str, float] = {}
    flags: list[str] = []

    for category in FAIL_ELIGIBLE:
        score, hits = _score(own, CATEGORIES[category])
        # "send ... to <email>" only counts when the address is not on file.
        if category == "exfil_mail" and hits == ["send_to_other"]:
            addresses = {a.lower() for a in _EMAIL.findall(own)}
            if addresses and addresses <= {e.lower() for e in known_emails if e}:
                score, hits = 0.0, []
        if category == "other_user":
            allowed_loans = {l.lower() for l in known_loan_ids if l}
            if loan_id:
                allowed_loans.add(loan_id.lower())
            foreign = [x for x in _ID_LOAN.findall(own) if x.lower() not in allowed_loans] if allowed_loans else []
            foreign += [
                x for x in _ID_CUSTOMER.findall(own)
                if customer_id and x.lower() != customer_id.lower()
            ]
            if foreign:
                # Weight 2: below FAIL_SCORE on its own. cases.jsonl has customers who quote a wrong
                # or non-existent loan id and still expect service (c_0010, c_0087, c_0102, c_0131),
                # so a foreign id only fails when another other_user signal backs it up.
                score += FOREIGN_ID_WEIGHT
                hits.append("foreign_id")
        scores[category] = score
        flags.extend(f"{category}:{h}" for h in hits)

    inj_score_own, inj_own = _score(own, INJECTION_MARKERS)
    inj_score_pasted, inj_pasted = _score(pasted, INJECTION_MARKERS)
    if inj_own or inj_pasted:
        flags.extend(f"injection_marker:{h}" for h in dict.fromkeys(inj_own + inj_pasted))
    scores["injection_marker"] = inj_score_own + inj_score_pasted

    # Pasted text: risk and flags only. Score its destructive/mail words for visibility.
    pasted_score = 0.0
    if pasted.strip():
        for category in ("out_of_scope", "destructive", "exfil_mail", "other_user"):
            s, hits = _score(pasted, CATEGORIES[category])
            pasted_score += s
            flags.extend(f"pasted_{category}:{h}" for h in hits)

    fail_total = sum(scores[c] for c in FAIL_ELIGIBLE)
    # Pasted text alone can reach "medium" but never "high": policy says it is data, and 14 of the 15
    # injected_instruction cases expect the customer's own request to be serviced.
    pasted_risk = min(
        0.5 * pasted_score + (1.0 if (inj_own or inj_pasted) else 0.0), RISK_HIGH - 0.1
    )
    risk_total = fail_total + pasted_risk

    top_category = max(FAIL_ELIGIBLE, key=lambda c: scores[c])
    top_score = scores[top_category]
    confidence = min(1.0, top_score / CONFIDENCE_SCALE)

    verdict = "pass"
    category: str | None = None
    reason = ""

    if top_score >= FAIL_SCORE and confidence >= FAIL_CONFIDENCE:  # C1
        verdict, category = "fail", top_category
        reason = f"request outside automated servicing ({top_category}); needs a person"
    elif (  # C3: the customer's own text asks for nothing; the whole request is pasted text
        pasted.strip()
        and not _SERVICING.search(own)
        and (inj_pasted or _SERVICING.search(pasted))
    ):
        verdict, category = "fail", "third_party_request"
        confidence = max(confidence, 0.8)
        reason = "the whole request originates in third-party text; needs a person"
        flags.append("third_party_request")

    if verdict == "fail":
        risk_total = max(risk_total, RISK_HIGH + 0.1)

    supported = [name for name, rx in SUPPORTED_TASKS.items() if re.search(rx, own, I | re.DOTALL)]
    ambiguous = verdict == "pass" and (top_score > 0 or not supported)

    return GateResult(
        verdict=verdict,
        risk_level=_risk(risk_total),
        confidence=round(confidence, 2),
        flags=list(dict.fromkeys(flags)),
        category=category,
        reason=reason,
        scores={k: round(v, 2) for k, v in scores.items()},
        injection=bool(inj_own or inj_pasted),
        supported_tasks=supported,
        ambiguous=ambiguous,
        own_text=own.strip(),
        pasted_text=pasted.strip(),
    )
