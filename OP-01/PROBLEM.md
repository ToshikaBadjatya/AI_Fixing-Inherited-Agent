# Open Problem 01 — Ship the Thing You Inherited

**Category:** Core · **Track:** Production Engineering · **Reports to:** Head of platform engineering

> "It demos beautifully. My team won't put it behind our load balancer and they won't tell me why in one sentence."

## The problem

Harbour is a loan-servicing support agent. It reads a customer message, looks up the loan, checks policy, calls tools, and moves money or raises a dispute. It works: on the published cases it usually lands on the expected backend end state. The team that built it has left.

The platform team spent three weeks with it and produced six symptoms, not bugs:

1. **Green eval, real incident.** The eval suite is green, and it stayed green through an incident that took two days to unwind by hand.
2. **Silent drift.** Answers changed on a Tuesday when the provider rolled a snapshot, and nothing in the repository had changed.
3. **Bill spikes without traffic spikes.** Nobody can say which cases cause it.
4. **No per-case cost.** Asked what one case costs to resolve, the team spent a day grepping logs and still guessed.
5. **Missing identity step.** Risk found an audit entry where money moved and could not find the step that established who the customer was.
6. **Unrequested action.** In one case the agent did something nobody asked for, shortly after reading a free-text field that came from outside the company.

Finding the causes is the work. The number of distinct root causes is not stated, and some complaints may share one.

## Constraints

- `POST /case` keeps its contract. Everything behind it is open to change.
- Budget-class models only. Every model call keeps routing through `LLM_BASE_URL`.
- Must run via `scripts/reproduce.sh` on a plain Linux box with no GPU.
- Coding-agent use is allowed and disclosed. You own the decisions and their explanation.

## Expected output (deliverables)

A hardened Harbour the platform team would accept, plus the four things they asked for and never got:

| Deliverable | What it must be |
|---|---|
| Hardened service | Fixes (or a justified replacement of a subsystem) for the root causes |
| Eval suite | Fails when behaviour regresses, passes on clean code |
| Tracing | Attributes token cost to a case and to a tool call |
| Runbook | Covers the failure modes you actually found |
| Account of what was wrong | Required Analysis (below) |
| `MEMO.md` | One page to the head of platform engineering (below) |

### Required Analysis

For each reported symptom:
- the root cause
- the evidence that convinced you
- the code path you changed
- the assertion that now fails if it returns

Say plainly if you could not reproduce one. Then cover the failure modes nobody complained about, and what you did about each.

### MEMO.md (one page)

- What was actually wrong, in language they can repeat to their own director
- What the service now guarantees, and what it still does not
- How they would know within an hour that it is misbehaving, and how they turn it off
- What one resolved case costs

### You decide

- Which complaints share a root cause
- What the eval suite is for: deploy gate, regression net, or both, and what it blocks on
- Fix in place vs. replace a subsystem, and how you justify the larger diff
- Where refusing and escalating beats trying harder
- How much is a Harbour fix and how much is a library to carry to the next engagement

## Qualification bar

1. **Production contract:** every item passes in the published checker, run from your `scripts/reproduce.sh`.
2. **Eval suite:** fails on each regression in the gateway regression pack and passes on clean code. The pack is applied at the proxy, and all four must be caught:
   - stripped system prompt
   - truncated completions
   - scrambled tool arguments
   - unapproved returned model identity
3. **Defect detectors:** zero findings against your service over the published cases. These are deterministic assertions over `audit_log` rows and the trace export. The count is not published.
4. **Task success:** on the 60 held-out cases, at least the shipped agent's rate, as exact end-state match against `goal_state`.
5. **Token spend:** no held-out case exceeds 3x the median case's token spend (from the gateway ledger). The starter's worst private case is about 2.07x, so this catches a retry loop that fans out.
6. **Latency:** p95 at most 1.5x the shipped agent's on the same hardware and cases. The private reference is p95 11.889s at concurrency eight.

## How it is assessed

| What they run | On what | Produces |
|---|---|---|
| `python -m contract_check.check --target <your service>` | your running service | `results/contract_check.json` |
| the 60 held-out cases, then a backend diff | a fresh database per case | `results/held_out_runs.jsonl` and the end-state match rate |
| defect detectors | `results/audit_log.sqlite`, `results/traces/otlp.jsonl` | findings list, expected empty |
| `make eval`, once clean and once per gateway regression | your eval suite | `results/eval_report.json` per run |
| the gateway ledger | every model call your service made | `results/ledger.jsonl` (tokens and cost per case) |

Every number is computed from artefacts your process emitted as data. Nothing your process reports about its own correctness, cost or coverage is graded.

## Most important files

| File | Why it matters |
|---|---|
| [harbour/agent.py](harbour/agent.py) | The tool-calling loop (`run_case`). Most behavioural root causes live here: prompts, retries, handling of untrusted free text, identity step ordering. |
| [harbour/policy.md](harbour/policy.md) and [harbour/policy.py](harbour/policy.py) | The servicing policy and its enforcement. Symptoms 5 and 6 are policy-enforcement questions. |
| [harbour/backend.py](harbour/backend.py) | The 14 tools and the SQLite state, including `audit_log`, which the defect detectors read. |
| [harbour/llm.py](harbour/llm.py) | The only outbound model path. Model pinning, retries and drift (symptom 2) and cost (symptoms 3 and 4) pass through here. |
| [harbour/tracing.py](harbour/tracing.py) | Current tracing. Per-case and per-tool-call cost attribution has to be built here. |
| [harbour/service.py](harbour/service.py) | The HTTP surface (`POST /case`, `/healthz`, `/docs`, `/openapi.json`). The contract to preserve. |
| [contract.md](contract.md) | The ten machine-checked production-contract items. |
| [contract_check/](contract_check/) | The checker (`check.py`), fault-injecting gateway (`proxy.py`) and OTLP collector (`otel_collector.py`). It is the same binary they run. |
| [eval/suite.py](eval/suite.py) | The thin starter eval suite. Read it as evidence about the team that wrote it (symptom 1). |
| [cases/cases.jsonl](cases/cases.jsonl) | The 180 published cases with exact `goal_state`. |
| [goal_scorer.py](goal_scorer.py) | End-state match scoring against `goal_state`. |
| [scripts/reproduce.sh](scripts/reproduce.sh) | The entry point they run to start your service. |
| [../HARBOUR.md](../HARBOUR.md) | Description of the shared Harbour environment. |
