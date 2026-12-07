#!/usr/bin/env python3
"""Post the cost-spike findings of a scored run to Phoenix as trace annotations.

    python eval/deploy_gate/run_deploy_gate.py --out <out> --cases <cases.jsonl>   # writes deploy_results.json
    python eval/deploy_gate/phoenix_annotate.py --out <out> [--phoenix http://localhost:6006]

One ``cost_spike`` annotation for each case that is a cost spike (spend over --spike-ratio x the run median) and none
for the others. The label is ``spike``, the score is spend / run median and the explanation lists the reason codes
(COST_SPIKE plus the causes found: WRONG_TOOL, REPEATED_CALL, EXTRA_CALLS, RETRY_ATTEMPT, COLD_CACHE, LARGE_TOOL_RESULT,
ESCALATED_AFTER_WRITE), spend, calls and tool sequence. One note on the first spike trace summarises the run. The annotation identifier is
fixed, so running this again updates the annotations instead of adding duplicates. The note is append-only in Phoenix.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any


def _post(base: str, path: str, body: dict[str, Any]) -> int:
    req = urllib.request.Request(base.rstrip("/") + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status


def build(rows: list[dict], results: dict[str, dict], median: float | None, ratio: float) -> list[dict]:
    data = []
    for row in rows:
        m = row["metrics"]
        trace_id = results[row["case_id"]].get("trace_id")
        if not trace_id:
            continue
        reasons = m.get("spike_reasons") or []
        if not reasons:
            continue  # only cost-spike cases are annotated
        spend = m.get("spend_usd")
        score = round(spend / median, 3) if spend is not None and median else None
        tools = " > ".join(s["tool"] for s in row["steps"])
        explain = (f"spend ${spend:.5f} = {score}x run median ${median:.5f} (limit {ratio:g}x). "
                   f"reasons: {', '.join(reasons) or 'none'}. calls={m.get('model_calls')} "
                   f"attempts={m.get('attempts') or 1} cold_calls={m.get('cold_calls')}. tools: {tools}"
                   if spend is not None and median else f"no spend figure. tools: {tools}")
        findings = row.get("wrong_tool", []) + [f["message"] for c in ("C2", "T5") for f in row["checks"][c]["findings"]]
        data.append({
            "trace_id": trace_id, "name": "cost_spike", "annotator_kind": "CODE", "identifier": "cost-spike-v1",
            "result": {"label": "spike", "score": score,
                       "explanation": explain + (" | " + "; ".join(findings) if findings else "")},
            "metadata": {"case_id": row["case_id"], "family": row["family"], "reasons": reasons,
                         "spend_usd": spend, "cost_usd": m.get("cost_usd"), "model_calls": m.get("model_calls")},
        })
    return data


def annotate(out: Path, phoenix: str = "http://localhost:6006", note: bool = False) -> int:
    """Post the cost-spike annotations of the scored run in ``out``. Returns how many cases were annotated.

    Both gates call this after scoring, so a cost spike shows in Phoenix whichever gate was run. The annotation
    identifier is fixed, so running both gates (or the same gate twice) updates the annotations, never duplicates them.
    ``note`` also appends the run summary as a note on the first spike trace; notes are append-only in Phoenix, so
    it is off unless asked for.
    """
    results = {r["case_id"]: r for r in json.loads((out / "results.json").read_text())}
    rows = json.loads((out / "deploy_results.json").read_text())
    budgets = json.loads((out / "deploy_report.json").read_text())["budgets"]
    median, ratio = budgets.get("median_usd"), budgets.get("spike_ratio") or 2.07
    data = build(rows, results, median, ratio)
    if not data:
        print("phoenix: no cost-spike cases; nothing to annotate")
        return 0
    print("phoenix: annotations", _post(phoenix, "/v1/trace_annotations?sync=true", {"data": data}), len(data))
    by_reason: dict[str, int] = {}
    for d in data:
        for r in d["metadata"]["reasons"]:
            by_reason[r] = by_reason.get(r, 0) + 1
    if note:
        text = (f"COST-SPIKE OBSERVABILITY. {len(data)}/{len(rows)} cases are cost spikes; median spend per case "
                f"${median:.5f}, spike limit {ratio:g}x. By reason: {by_reason}. Flagged: "
                + ", ".join(d["metadata"]["case_id"] for d in data)
                + ". Per-case detail is in the 'cost_spike' trace annotation (label, score = x median, reasons).")
        print("phoenix: note", _post(phoenix, "/v1/trace_notes", {"data": {"trace_id": data[0]["trace_id"], "note": text}}))
    return len(data)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="a scored run directory (results.json + deploy_*.json)")
    ap.add_argument("--phoenix", default="http://localhost:6006")
    ap.add_argument("--no-note", action="store_true", help="update the annotations only; notes are append-only in Phoenix")
    a = ap.parse_args()
    annotate(a.out, a.phoenix, note=not a.no_note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
