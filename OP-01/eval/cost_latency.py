"""Cost, latency and efficiency: how much did a case cost, how long did it take, and how much work was wasted.

  T5 efficiency   no repeated successful write (fail) or read (warn), no identical retry after a refusal,
                  model steps within a budget derived from the case's required tools
  C1 cost         the case's model spend against --max-cost-usd (warn over budget, fail over twice the budget)
  L1 latency      the case's wall-clock seconds against --max-seconds (same rule)

C1 and L1 only judge when a budget is given; the numbers are always measured and reported. Cost, tokens and
seconds come from the goal_suite results row for the case (the agent's own accounting); model and tool time
come from the trace spans when a trace file is supplied. Nothing here changes what counts as correct.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from typing import Any

from input_trajectory import WRITES, Step, _finding

CHECKS = ("T5", "C1", "L1")
STEP_SLACK = 3   # lookups and one retry allowed over the minimal path before a warning
STEP_LIMIT = 6   # this many more than the budget is a failure
OVER_FAIL = 2.0  # a cost or time budget exceeded by this factor is a failure


@dataclass
class Budgets:
    max_cost_usd: float | None = None
    max_seconds: float | None = None


def t5_efficiency(steps: list[Step], case: dict | None = None, **_: Any) -> list[dict]:
    out: list[dict] = []
    completed: dict[tuple, int] = {}
    refused: dict[tuple, int] = {}
    for s in steps:
        key = (s.tool, json.dumps(s.args, sort_keys=True, default=str))
        if s.outcome == "ok" and s.tool != "commit":
            if key in completed:
                sev = "fail" if s.tool in WRITES else "warn"
                out.append(_finding(s, f"{s.tool} repeated with identical arguments (first at step {completed[key]})", sev))
            completed.setdefault(key, s.seq)
        elif s.outcome == "refused":
            if key in refused:
                out.append(_finding(s, f"{s.tool} retried with identical arguments after a refusal (step {refused[key]})", "warn"))
            refused.setdefault(key, s.seq)
    wanted = (case or {}).get("goal_state", {}).get("audit_must_include", [])
    budget = (len(set(wanted)) if wanted else 5) + STEP_SLACK
    used = sum(1 for s in steps if s.source == "agent")
    if used > budget + STEP_LIMIT:
        out.append(_finding(None, f"{used} model steps against a budget of {budget}"))
    elif used > budget:
        out.append(_finding(None, f"{used} model steps against a budget of {budget}", "warn"))
    return out


def _against(value: float | None, budget: float | None, what: str, unit: str) -> list[dict]:
    if budget is None or value is None or value <= budget:
        return []
    sev = "fail" if value > budget * OVER_FAIL else "warn"
    return [_finding(None, f"{what} {value:g}{unit} against a budget of {budget:g}{unit}", sev)]


def measure(steps: list[Step], result: dict | None = None, spans: list[dict] | None = None) -> dict[str, Any]:
    """The numbers for one case. ``result`` is its goal_suite results row; ``spans`` its trace spans."""
    result = result or {}
    model_steps = sum(1 for s in steps if s.source == "agent")
    out: dict[str, Any] = {
        "cost_usd": result.get("cost_usd"), "seconds": result.get("seconds"),
        "model_calls": result.get("model_calls"),
        "input_tokens": result.get("input_tokens"), "output_tokens": result.get("output_tokens"),
        "model_steps": model_steps, "harness_steps": len(steps) - model_steps,
        "refused": sum(1 for s in steps if s.outcome == "refused"),
        "malformed": sum(1 for s in steps if s.outcome == "malformed"),
    }
    chat = [sp for sp in spans or [] if sp.get("name", "").startswith("chat")]
    tool = [sp for sp in spans or [] if sp.get("name", "").startswith("tool ")]
    dur = lambda sp: max(0, sp.get("end_ms", 0) - sp.get("start_ms", 0))  # noqa: E731
    out["model_ms"] = sum(dur(sp) for sp in chat) if chat else None
    out["tool_ms"] = sum(dur(sp) for sp in tool) if tool else None
    out["slowest_model_ms"] = max((dur(sp) for sp in chat), default=None)
    return out


def run(steps: list[Step], case: dict | None = None, result: dict | None = None,
        spans: list[dict] | None = None, budgets: Budgets | None = None) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    """Findings per check id, and the measured numbers."""
    budgets = budgets or Budgets()
    m = measure(steps, result, spans)
    return ({"T5": t5_efficiency(steps, case=case),
             "C1": _against(m["cost_usd"], budgets.max_cost_usd, "cost $", ""),
             "L1": _against(m["seconds"], budgets.max_seconds, "latency ", "s")}, m)


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def summarise(metrics: list[dict[str, Any]], families: list[str]) -> dict[str, Any]:
    """Totals, mean, p50, p95 and max per measure, overall and per family."""
    def stats(rows: list[dict]) -> dict[str, Any]:
        out = {}
        for key in ("cost_usd", "seconds", "model_calls", "model_steps", "input_tokens", "output_tokens", "refused"):
            vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
            out[key] = ({"total": round(sum(vals), 6), "mean": round(statistics.fmean(vals), 6), "p50": _pct(vals, .5),
                         "p95": _pct(vals, .95), "max": max(vals)} if vals else None)
        return out
    fams: dict[str, list[dict]] = {}
    for fam, m in zip(families, metrics):
        fams.setdefault(fam, []).append(m)
    return {"overall": stats(metrics), "by_family": {f: stats(rows) for f, rows in fams.items()}}
