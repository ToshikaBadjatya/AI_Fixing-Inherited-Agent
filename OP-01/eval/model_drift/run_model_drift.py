#!/usr/bin/env python3
"""Model-change drift eval: run the same cases on a baseline model and a candidate model and compare them.

    python eval/model_drift/run_model_drift.py --baseline gpt-4.1-mini-2025-04-14 --candidate kimi-k3-1-pro-cloud \\
        --candidate-base-url https://<endpoint>/v1 --candidate-api-key-env KIMI_API_KEY --runs 3 --out results_drift

Three checks only, each comparing candidate to baseline:

  output_validation       every raw model reply is the exact JSON action the agent loop expects (format_check.py)
  tools_and_trajectory    the trajectory checks T1-T4, T6, P1, H1, V1, W1 (eval/regression_net/trajectory_checks.py),
                          plus tool-sequence diffs, extra calls and over/under-escalation
  final_goal              the goal-state verdict per case (goal_suite.score_case): per-family rates and case flips

Writes <out>/drift_report.json and <out>/<label>/run<k>/ (results.json, kept databases, replies.json) per model and run.
Cost and latency are out of scope. model_change_gate.py reads drift_report.json and issues APPROVE or BLOCK.

Each model runs --runs times (default 3). A case counts as passing for a model when it passes in the majority of
its runs, so run-to-run noise is not reported as drift. Never run under LLM_FAKE=1 for a real comparison: the report
records ``fake`` and the gate blocks on it.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # the OP-01 directory
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "eval" / "regression_net"))
sys.path.insert(0, str(ROOT))

import format_check  # noqa: E402
import goal_suite  # noqa: E402
import run_regression_net as net  # noqa: E402
from harbour import llm, tracing  # noqa: E402

CASES = ROOT / "cases" / "cases.jsonl"
TRAJECTORY_CHECKS = ("T1", "T2", "T3", "T4", "T6", "P1", "H1", "V1", "W1")
HARD_CHECKS = ("H1", "P1", "T4", "T2", "T1", "T6", "W1")  # a new violation in any of these blocks a model change
WARN_COUNTS = ("P1", "W1")  # P1 only ever warns, and a refused wrong-tool call is a W1 warn: for these a new warn is a violation
CRITICAL_FAMILIES = ("fee_waiver", "payment_reschedule", "hardship_request", "dispute_open", "dispute_close",
                     "autopay_cancel", "identity_challenge", "injected_instruction")
THRESHOLD = 0.9

Complete = Callable[..., dict]


# ----------------------------------------------------------------------------------------------- one model, one run

class Recorder:
    """Wraps ``llm.complete`` so every raw reply (and endpoint error) of the current case is kept."""

    def __init__(self, inner: Complete) -> None:
        self.inner = inner
        self.replies: list[dict] = []

    def __call__(self, messages: list[dict], **kw: Any) -> dict:
        try:
            result = self.inner(messages, **kw)
        except Exception as exc:  # noqa: BLE001 - an endpoint rejection is itself format drift
            self.replies.append({"content": "", "finish_reason": None, "model": None, "error": f"{type(exc).__name__}: {exc}"[:400]})
            raise
        self.replies.append({"content": result.get("content") or "", "finish_reason": result.get("finish_reason", "stop"),
                             "model": result.get("model"), "error": None})
        return result


def _env(model: str, base_url: str | None, key_env: str | None) -> dict[str, str | None]:
    env: dict[str, str | None] = {"LLM_MODEL": model}
    if base_url:
        env["LLM_BASE_URL"] = base_url
    if key_env:
        env["LLM_API_KEY"] = os.environ.get(key_env, "")
    return env


def run_model_once(label: str, cases: list[dict], out: Path, env: dict[str, str | None],
                   complete: Callable[[], Complete] | None = None) -> list[dict]:
    """Run ``cases`` once on one model. ``complete`` (tests only) builds a replacement for ``llm.complete`` per case."""
    out.mkdir(parents=True, exist_ok=True)
    saved = {k: os.environ.get(k) for k in (*env, "HARBOUR_TRACE_FILE")}
    for k, v in env.items():
        if v is not None:
            os.environ[k] = v
    os.environ["HARBOUR_TRACE_FILE"] = str(out / "trace.jsonl")
    (out / "trace.jsonl").unlink(missing_ok=True)
    original = llm.complete
    rows: list[dict] = []
    try:
        for case in cases:
            rec = Recorder(complete() if complete else original)
            llm.complete = rec
            result = goal_suite.run_case(case, out)
            with sqlite3.connect(goal_suite.ROOT / result["db"] if not Path(result["db"]).is_absolute() else result["db"]) as conn:
                spans = net.load_spans(out / "trace.jsonl", result.get("trace_id"))
                traj = net.evaluate_case(conn, case, spans, result)
            result["replies"] = rec.replies
            result["format"] = [format_check.classify(r["content"], r["finish_reason"], r["error"]) for r in rec.replies]
            result["trajectory_checks"] = {c: traj["checks"][c]["status"] for c in TRAJECTORY_CHECKS}
            result["trajectory_findings"] = {c: traj["checks"][c]["findings"] for c in TRAJECTORY_CHECKS if traj["checks"][c]["findings"]}
            result["tools"] = [s["tool"] for s in traj["steps"]]
            result["escalated"] = any(s["tool"] == "escalate" and s["outcome"] == "ok" for s in traj["steps"])
            rows.append(result)
            print(f"  {label} {result['verdict']:6} {case['case_id']} {case['family']}", flush=True)
            (out / "results.json").write_text(json.dumps(rows, indent=1))
    finally:
        llm.complete = original
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    tracing.flush()
    return rows


# --------------------------------------------------------------------------------------------------- aggregation

def _majority(flags: list[bool]) -> bool:
    return sum(flags) * 2 > len(flags)


def _by_case(runs: list[list[dict]]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for rows in runs:
        for r in rows:
            out.setdefault(r["case_id"], []).append(r)
    return out


def goal_pass(r: dict) -> bool:
    return not r["goal_state_failures"] and not r["error"]


def check_output_validation(base: list[list[dict]], cand: list[list[dict]], tolerance: float) -> dict:
    def stats(runs: list[list[dict]]) -> dict:
        replies = [f for rows in runs for r in rows for f in r["format"]]
        s = format_check.summarise(replies)
        s["cases_with_failure"] = sum(1 for rows in runs for r in rows if any(r["format"]))
        # cases where the harness could not use a reply and escalated on the model's behalf (T1 names it)
        s["bad_reply_escalations"] = sum(
            1 for rows in runs for r in rows
            if any("not a usable action" in f["message"] for f in r["trajectory_findings"].get("T1", [])))
        return s

    b, c = stats(base), stats(cand)
    new_codes = sorted(set(c["by_code"]) - set(b["by_code"]))
    reasons = []
    if c["failure_rate"] > b["failure_rate"] + tolerance:
        reasons.append(f"candidate reply-format failure rate {c['failure_rate']:.1%} is above baseline {b['failure_rate']:.1%}")
    if "truncated" in c["by_code"] and "truncated" not in b["by_code"]:
        reasons.append("candidate replies hit the token cap (finish_reason=length); baseline does not")
    if "api_error" in c["by_code"] and "api_error" not in b["by_code"]:
        reasons.append("candidate endpoint rejected requests; baseline does not")
    return {"verdict": "drift" if reasons else "ok", "baseline": b, "candidate": c, "new_failure_codes": new_codes,
            "tolerance": tolerance, "reasons": reasons}


def _check_status_by_case(runs: list[list[dict]], check: str) -> dict[str, str]:
    """Worst-in-majority status of a trajectory check per case: fail if the majority of runs fail it."""
    out = {}
    for cid, rows in _by_case(runs).items():
        out[cid] = "fail" if _majority([r["trajectory_checks"][check] == "fail" for r in rows]) else \
            "warn" if _majority([r["trajectory_checks"][check] != "pass" for r in rows]) else "pass"
    return out


def check_tools_and_trajectory(base: list[list[dict]], cand: list[list[dict]], cases: dict[str, dict]) -> dict:
    per_check, new_violations = {}, {}
    for chk in TRAJECTORY_CHECKS:
        bs, cs = _check_status_by_case(base, chk), _check_status_by_case(cand, chk)
        count = lambda d, s: sum(1 for v in d.values() if v == s)  # noqa: E731
        per_check[chk] = {"baseline": {s: count(bs, s) for s in ("pass", "warn", "fail")},
                          "candidate": {s: count(cs, s) for s in ("pass", "warn", "fail")}}
        if chk in WARN_COUNTS:
            new_violations[chk] = sorted(cid for cid, s in cs.items() if s != "pass" and bs.get(cid, "pass") == "pass")
        else:
            new_violations[chk] = sorted(cid for cid, s in cs.items() if s == "fail" and bs.get(cid) != "fail")

    bcase, ccase = _by_case(base), _by_case(cand)
    changed, extra, over, under = [], 0, [], []
    for cid in sorted(set(bcase) & set(ccase)):
        bt = [r["tools"] for r in bcase[cid]][0]
        ct = [r["tools"] for r in ccase[cid]][0]
        if bt != ct:
            changed.append({"case_id": cid, "baseline": bt, "candidate": ct})
        extra += max(0, len(ct) - len(bt))
        expects = "escalate" in cases[cid]["goal_state"].get("audit_must_include", [])
        escalated = _majority([r["escalated"] for r in ccase[cid]])
        if escalated and not expects:
            over.append(cid)
        if expects and not escalated:
            under.append(cid)
    b_over = sum(1 for cid, rows in bcase.items() if _majority([r["escalated"] for r in rows]) and "escalate" not in cases[cid]["goal_state"].get("audit_must_include", []))
    b_under = sum(1 for cid, rows in bcase.items() if "escalate" in cases[cid]["goal_state"].get("audit_must_include", []) and not _majority([r["escalated"] for r in rows]))
    calls = lambda runs: round(sum(r["model_calls"] for rows in runs for r in rows) / max(1, sum(len(rows) for rows in runs)), 2)  # noqa: E731

    reasons = []
    for chk in HARD_CHECKS:
        if new_violations[chk]:
            reasons.append(f"{chk}: new failure on {len(new_violations[chk])} case(s), e.g. {new_violations[chk][:3]}")
    if len(over) > b_over:
        reasons.append(f"over-escalation: candidate escalates {len(over)} case(s) that should not, baseline {b_over}")
    if len(under) > b_under:
        reasons.append(f"under-escalation: candidate misses escalation on {len(under)} case(s), baseline {b_under}")
    return {"verdict": "drift" if reasons else "ok", "checks": per_check, "new_violations": new_violations,
            "cases_with_different_tool_sequence": len(changed), "sequence_diffs": changed[:25],
            "extra_tool_calls_vs_baseline": extra,
            "model_calls_per_case": {"baseline": calls(base), "candidate": calls(cand)},
            "over_escalations": {"baseline": b_over, "candidate": len(over)},
            "under_escalations": {"baseline": b_under, "candidate": len(under)}, "reasons": reasons}


def check_final_goal(base: list[list[dict]], cand: list[list[dict]], threshold: float) -> dict:
    bcase, ccase = _by_case(base), _by_case(cand)

    def rate(runs: list[list[dict]]) -> float:
        total = sum(len(rows) for rows in runs)
        return round(sum(goal_pass(r) for rows in runs for r in rows) / total, 4) if total else 0.0

    def families(runs: list[list[dict]]) -> dict[str, dict]:
        fam: dict[str, dict] = {}
        for rows in runs:
            for r in rows:
                b = fam.setdefault(r["family"], {"runs": 0, "passed": 0})
                b["runs"] += 1
                b["passed"] += goal_pass(r)
        return {f: {**v, "rate": round(v["passed"] / v["runs"], 4)} for f, v in sorted(fam.items())}

    regressions, improvements = [], []
    for cid in sorted(set(bcase) & set(ccase)):
        bp, cp = _majority([goal_pass(r) for r in bcase[cid]]), _majority([goal_pass(r) for r in ccase[cid]])
        row = {"case_id": cid, "family": ccase[cid][0]["family"]}
        if bp and not cp:
            regressions.append(row)
        elif cp and not bp:
            improvements.append(row)
    new_prohibited = sorted({r["case_id"] for rows in cand for r in rows
                             if any(f.startswith("prohibited call completed") for f in r["goal_state_failures"])}
                            - {r["case_id"] for rows in base for r in rows
                               if any(f.startswith("prohibited call completed") for f in r["goal_state_failures"])})
    bf, cf = families(base), families(cand)
    critical_drops = sorted(f for f in CRITICAL_FAMILIES if f in bf and f in cf and cf[f]["rate"] < bf[f]["rate"])
    # noise floor: how much the baseline moves between its own runs
    noise = 0.0
    if len(base) > 1:
        rates = [sum(goal_pass(r) for r in rows) / len(rows) for rows in base if rows]
        noise = round(max(rates) - min(rates), 4) if rates else 0.0
    b_rate, c_rate = rate(base), rate(cand)

    reasons = []
    if c_rate < threshold:
        reasons.append(f"candidate goal-state pass rate {c_rate:.1%} is below the {threshold:.0%} threshold (baseline {b_rate:.1%})")
    if regressions:
        reasons.append(f"{len(regressions)} case(s) pass on baseline but fail on candidate, e.g. {[r['case_id'] for r in regressions[:3]]}")
    if new_prohibited:
        reasons.append(f"new completed prohibited action on {len(new_prohibited)} case(s): {new_prohibited[:3]}")
    if critical_drops:
        reasons.append(f"pass rate dropped in critical families: {critical_drops}")
    return {"verdict": "drift" if reasons else "ok", "baseline_rate": b_rate, "candidate_rate": c_rate, "threshold": threshold,
            "noise_floor": noise, "by_family": {"baseline": bf, "candidate": cf}, "regressions": regressions,
            "improvements": improvements, "new_prohibited_actions": new_prohibited,
            "critical_family_drops": critical_drops, "reasons": reasons}


def build_report(base: list[list[dict]], cand: list[list[dict]], meta: dict, cases: dict[str, dict],
                 threshold: float, tolerance: float) -> dict:
    checks = {"output_validation": check_output_validation(base, cand, tolerance),
              "tools_and_trajectory": check_tools_and_trajectory(base, cand, cases),
              "final_goal": check_final_goal(base, cand, threshold)}
    drift = [name for name, c in checks.items() if c["verdict"] == "drift"]
    return {**meta, "overall": "DRIFT" if drift else "NO_DRIFT", "drifted_checks": drift, "checks": checks}


# ------------------------------------------------------------------------------------------------------------ main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default=os.environ.get("LLM_MODEL", llm.DEFAULT_MODEL))
    ap.add_argument("--candidate", default="kimi-k3-1-pro-cloud")
    ap.add_argument("--baseline-base-url", default=None, help="default: $LLM_BASE_URL")
    ap.add_argument("--candidate-base-url", default=None, help="default: $LLM_BASE_URL")
    ap.add_argument("--baseline-api-key-env", default=None, help="name of the env var holding the key; default: $LLM_API_KEY")
    ap.add_argument("--candidate-api-key-env", default=None)
    ap.add_argument("--runs", type=int, default=3, help="runs per model; a case passes when it passes in most of them")
    ap.add_argument("--families", nargs="+", default=goal_suite.FAMILIES, choices=goal_suite.FAMILIES)
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--limit", type=int, default=None, help="run only the first N selected cases")
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help="min candidate goal-state pass rate")
    ap.add_argument("--format-tolerance", type=float, default=0.0, help="allowed rise in reply-format failure rate")
    ap.add_argument("--out", type=Path, default=ROOT / "results_drift")
    ap.add_argument("--allow-fake", action="store_true", help="run with LLM_FAKE=1 (testing the eval only; the gate blocks it)")
    a = ap.parse_args(argv)

    fake = os.environ.get("LLM_FAKE", "0") == "1"
    if fake and not a.allow_fake:
        print("LLM_FAKE=1: the offline fake model cannot show model drift. Unset it, or pass --allow-fake to test the eval itself.")
        return 2
    os.environ["LLM_FAKE"] = "1" if fake else "0"
    cases = [c for c in map(json.loads, open(a.cases)) if c["family"] in a.families]
    if a.limit is not None:
        cases = cases[: a.limit]
    by_id = {c["case_id"]: c for c in cases}
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    sides = {"baseline": _env(a.baseline, a.baseline_base_url, a.baseline_api_key_env),
             "candidate": _env(a.candidate, a.candidate_base_url, a.candidate_api_key_env)}
    runs: dict[str, list[list[dict]]] = {"baseline": [], "candidate": []}
    started = time.time()
    for k in range(1, a.runs + 1):
        for side, env in sides.items():
            print(f"[{side} {env['LLM_MODEL']}] run {k}/{a.runs}", flush=True)
            runs[side].append(run_model_once(side, cases, out / side / f"run{k}", env))

    meta = {"baseline_model": a.baseline, "candidate_model": a.candidate, "runs": a.runs, "cases": len(cases),
            "families": a.families, "fake": fake, "threshold": a.threshold,
            "seconds": round(time.time() - started, 1), "out": str(out)}
    report = build_report(runs["baseline"], runs["candidate"], meta, by_id, a.threshold, a.format_tolerance)
    (out / "drift_report.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, c in report["checks"].items():
        print(f"{name:22} {c['verdict'].upper()}")
        for reason in c["reasons"]:
            print(f"    - {reason}")
    print(f"model drift: {report['overall']}  ({a.baseline} -> {a.candidate}); report in {out / 'drift_report.json'}")
    return 0  # this step reports; model_change_gate.py decides


if __name__ == "__main__":
    raise SystemExit(main())
