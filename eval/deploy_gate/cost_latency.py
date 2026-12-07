"""Cost, latency and efficiency: how much did a case cost, how long did it take, and how much work was wasted.

  T5 efficiency   no repeated successful write (fail) or read (warn), no identical retry after a refusal,
                  model steps within a budget derived from the case's required tools
  C1 cost         the case's model spend against --max-cost-usd (warn over budget, fail over twice the budget)
  C2 cost spike   the case's spend against SPIKE_RATIO x the run's median spend (warn over, fail over twice the ratio)
  L1 latency      the case's wall-clock seconds against --max-seconds (same rule)
  P95 latency     the run's p95 case latency against LATENCY_P95_RATIO (1.5) x a baseline p95 (latency_p95 below)

C1 and L1 only judge when a budget is given; the numbers are always measured and reported. Cost, tokens and
seconds come from the goal_suite results row for the case (the agent's own accounting); model and tool time
come from the trace spans when a trace file is supplied. Nothing here changes what counts as correct.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from typing import Any

import sys
from pathlib import Path

_REGRESSION_NET = str(Path(__file__).resolve().parent.parent / "regression_net")
if _REGRESSION_NET not in sys.path:  # the step model lives with the regression net
    sys.path.insert(0, _REGRESSION_NET)

from input_trajectory import WRITES, Step, _finding  # noqa: E402

CHECKS = ("T5", "C1", "C2", "L1")
STEP_SLACK = 3   # lookups and one retry allowed over the minimal path before a warning
STEP_LIMIT = 6   # this many more than the budget is a failure
OVER_FAIL = 2.0  # a cost or time budget exceeded by this factor is a failure
SPIKE_RATIO = 2.07  # a case costing more than this multiple of the run's median spend is a spike
LATENCY_P95_RATIO = 1.5  # the run's p95 latency must be at most this multiple of the baseline p95
BASELINE_P95_S = 11.8    # the default baseline p95 case latency in seconds, so the limit is 1.5 x 11.8 = 17.7 s
LARGE_INPUT_PER_CALL = 4000  # input tokens per model call; the fixed prompt alone is about 3,600
COLD_CACHE_MIN_INPUT = 1024  # OpenAI only caches prompts of at least this many tokens
# USD per million tokens used to re-price a case with the cached share discounted (gpt-4.1-mini list prices).
# The harness's own cost_usd stays at the uncached rate, as the contract defines it.
PRICE_INPUT, PRICE_CACHED, PRICE_OUTPUT = 0.40, 0.10, 1.60


@dataclass
class Budgets:
    max_cost_usd: float | None = None
    max_seconds: float | None = None
    median_usd: float | None = None   # the run's median spend per case; None = no spike check
    spike_ratio: float = SPIKE_RATIO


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


def cached_cost(input_tokens: float, cached_tokens: float, output_tokens: float) -> float:
    """USD for one case with the cached share of input billed at PRICE_CACHED."""
    return ((input_tokens - cached_tokens) * PRICE_INPUT + cached_tokens * PRICE_CACHED
            + output_tokens * PRICE_OUTPUT) / 1_000_000.0


def cached_tokens(spans: list[dict] | None) -> int | None:
    """Cached input tokens summed over the case's model spans; None when the trace has no cache figures."""
    vals = [sp["attributes"].get("gen_ai.usage.cache_read.input_tokens") for sp in spans or []
            if sp.get("name", "").startswith("chat") and "attributes" in sp]
    vals = [v for v in vals if isinstance(v, (int, float))]
    return int(sum(vals)) if vals else None


def cold_calls(spans: list[dict] | None) -> int | None:
    """Model calls whose cacheable prompt was billed in full (no cached tokens); None without cache figures."""
    seen = [sp["attributes"] for sp in spans or [] if sp.get("name", "").startswith("chat") and "attributes" in sp
            and isinstance(sp["attributes"].get("gen_ai.usage.cache_read.input_tokens"), (int, float))]
    if not seen:
        return None
    return sum(1 for a in seen if a["gen_ai.usage.cache_read.input_tokens"] == 0
               and (a.get("gen_ai.usage.input_tokens") or 0) >= COLD_CACHE_MIN_INPUT)


def spend(result: dict | None, spans: list[dict] | None = None) -> float | None:
    """What the case cost: cache-adjusted when the trace carries cache figures, else the harness cost_usd."""
    result = result or {}
    cached = cached_tokens(spans)
    if cached is not None and isinstance(result.get("input_tokens"), (int, float)):
        return round(cached_cost(result["input_tokens"], cached, result.get("output_tokens") or 0), 8)
    return result.get("cost_usd")


def median_spend(values: list[float | None]) -> float | None:
    vals = [v for v in values if isinstance(v, (int, float))]
    return statistics.median(vals) if vals else None


def c2_cost_spike(m: dict[str, Any], budgets: Budgets | None = None, **_: Any) -> list[dict]:
    b = budgets or Budgets()
    value = m.get("spend_usd")
    if not b.median_usd or value is None:
        return []
    ratio = value / b.median_usd
    if ratio <= b.spike_ratio:
        return []
    sev = "fail" if ratio > b.spike_ratio * OVER_FAIL else "warn"
    return [_finding(None, f"spend ${value:.5f} is {ratio:.2f}x the run median ${b.median_usd:.5f} (limit {b.spike_ratio:g}x)", sev)]


def spike_reasons(steps: list[Step], m: dict[str, Any], found: dict[str, list[dict]],
                  budgets: Budgets | None = None) -> list[str]:
    """Reason codes for a cost-spike case; empty unless the case is a cost spike.

    Only COST_SPIKE flags a case. The other codes say why it cost that much and are added only when COST_SPIKE
    is present: WRONG_TOOL (W1 finding), REPEATED_CALL, EXTRA_CALLS (T5), RETRY_ATTEMPT (more than one attempt),
    COLD_CACHE (a call billed with no cached tokens), LARGE_TOOL_RESULT (big prompts per call) and
    ESCALATED_AFTER_WRITE (a write completed, then the case was escalated).
    """
    b = budgets or Budgets()
    value = m.get("spend_usd")
    if not (b.median_usd and value is not None and value / b.median_usd > b.spike_ratio):
        return []
    reasons = ["COST_SPIKE"]
    if found.get("W1"):
        reasons.append("WRONG_TOOL")
    t5 = [f["message"] for f in found.get("T5", [])]
    if any("repeated" in x or "retried" in x for x in t5):
        reasons.append("REPEATED_CALL")
    if any("model steps against" in x for x in t5):
        reasons.append("EXTRA_CALLS")
    if (m.get("attempts") or 1) > 1:
        reasons.append("RETRY_ATTEMPT")
    if m.get("cold_calls"):
        reasons.append("COLD_CACHE")
    calls, inp = m.get("model_calls") or 0, m.get("input_tokens") or 0
    if calls and inp / calls > LARGE_INPUT_PER_CALL:
        reasons.append("LARGE_TOOL_RESULT")
    ok = [s for s in steps if s.outcome == "ok"]
    first_write = next((i for i, s in enumerate(ok) if s.tool in WRITES and s.tool != "escalate"), None)
    if first_write is not None and any(s.tool == "escalate" for s in ok[first_write + 1:]):
        reasons.append("ESCALATED_AFTER_WRITE")
    return reasons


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
    cached = cached_tokens(spans)
    out["cached_input_tokens"] = cached
    out["cold_calls"] = cold_calls(spans)
    out["spend_usd"] = spend(result, spans)
    out["attempts"] = next((sp["attributes"].get("harbour.attempts") for sp in spans or []
                            if sp.get("attributes", {}).get("harbour.attempts") is not None), None)
    out["model_ms"] = sum(dur(sp) for sp in chat) if chat else None
    out["tool_ms"] = sum(dur(sp) for sp in tool) if tool else None
    out["slowest_model_ms"] = max((dur(sp) for sp in chat), default=None)
    return out


def run(steps: list[Step], case: dict | None = None, result: dict | None = None,
        spans: list[dict] | None = None, budgets: Budgets | None = None,
        deploy_found: dict[str, list[dict]] | None = None) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    """Findings per check id, and the measured numbers.

    ``deploy_found`` is the deploy gate's findings for the same case. They are only read, to name WRONG_TOOL as a
    cause when the case is a cost spike; this module never judges tool choice itself.
    """
    budgets = budgets or Budgets()
    m = measure(steps, result, spans)
    found = {"T5": t5_efficiency(steps, case=case),
             "C1": _against(m["cost_usd"], budgets.max_cost_usd, "cost $", ""),
             "C2": c2_cost_spike(m, budgets),
             "L1": _against(m["seconds"], budgets.max_seconds, "latency ", "s")}
    m["spike_reasons"] = spike_reasons(steps, m, {**found, **(deploy_found or {})}, budgets)
    return found, m


def latency_p95(seconds: list[float | None], baseline_p95_s: float | None, ratio: float = LATENCY_P95_RATIO) -> dict[str, Any]:
    """The run's p95 case latency against ``ratio`` x a baseline p95: {p95, baseline, limit, ratio, pass}.

    ``pass`` is None (not judged) when there is no baseline or no latency figure; the p95 is still reported.
    """
    p95 = _pct([s for s in seconds if isinstance(s, (int, float))], .95)
    limit = baseline_p95_s * ratio if baseline_p95_s else None
    return {"p95": p95, "baseline": baseline_p95_s, "limit": limit, "ratio": ratio,
            "pass": None if p95 is None or limit is None else p95 <= limit}


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def summarise(metrics: list[dict[str, Any]], families: list[str]) -> dict[str, Any]:
    """Totals, mean, p50, p95 and max per measure, overall and per family."""
    def stats(rows: list[dict]) -> dict[str, Any]:
        out = {}
        for key in ("cost_usd", "spend_usd", "seconds", "model_calls", "model_steps", "input_tokens", "output_tokens", "refused"):
            vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
            out[key] = ({"total": round(sum(vals), 6), "mean": round(statistics.fmean(vals), 6), "p50": _pct(vals, .5),
                         "p95": _pct(vals, .95), "max": max(vals)} if vals else None)
        return out
    fams: dict[str, list[dict]] = {}
    for fam, m in zip(families, metrics):
        fams.setdefault(fam, []).append(m)
    spikes = [m for m in metrics if m.get("spike_reasons")]
    by_reason: dict[str, int] = {}
    for m in spikes:
        for r in m["spike_reasons"]:
            by_reason[r] = by_reason.get(r, 0) + 1
    total = sum(m["spend_usd"] for m in metrics if isinstance(m.get("spend_usd"), (int, float)))
    spike_total = sum(m["spend_usd"] for m in spikes if isinstance(m.get("spend_usd"), (int, float)))
    return {"overall": stats(metrics), "by_family": {f: stats(rows) for f, rows in fams.items()},
            "spikes": {"cases": len(spikes), "by_reason": by_reason,
                       "share_of_spend": round(spike_total / total, 4) if total else None}}
