# Ship the Thing You Inherite
# MEMO

## 1. Context

- Harbour is a loan-servicing support agent: it reads a customer message, looks up the loan, checks policy, calls tools, and moves money or raises a dispute.
- The backend is SQLite with 14 tools and an `audit_log` written by the tool layer.
- Every model call routes through `LLM_BASE_URL`.
- 180 cases with exact expected end states are published; 60 more are held out.

## 2. Problem Statement

Symptoms reported by the platform team:

- The eval suite stayed green through an incident that took two days to unwind by hand.
- Answers changed when the provider rolled a model snapshot, with no change in the repository.
- Bills spike without traffic spikes, and nobody can say which cases cause it.
- There is no per-case cost figure.
- Money moved with no identity step that Risk could find in the audit log.
- The agent took an unrequested action after reading free text from outside the company.

## 3. Existing Architecture
<img width="1036" height="659" alt="Screenshot 2026-12-12 at 1 51 16 AM" src="https://github.com/user-attachments/assets/89c529c3-48e9-44df-8c8d-386d03606d53" />



## 4. Proposed Solution

In the repository now (effect not yet summarised here):

- Pre-gate that hands out-of-scope cases to a person (`harbour/gate.py`).
- Authorization check before each tool call (`harbour/authz.py`).
- Token usage and cost recorded per model call and totalled per case (`harbour/llm.py`, `harbour/tracing.py`).
- Regression net validate cases against policies, inputs, trajectory and outputs 
- Deploy gate that rejects on critical regressions, safety failures, a pass rate below 90%, wasted or repeated calls, or p95 latency above 17.7 s. Cases spending more than 2.07x the run's median are flagged with likely causes (such as a wrong tool or a repeated call); 
- Model gate to compare a candidate model with the current one on reply format, tool use and final outcome, and block the change on drift. It is run manually when a model change is considered.
- Prompt caching: the fixed part of the system prompt comes first so the provider can reuse it. This lowers billed input cost, not the number of tokens, and the contract's cost figure is still priced at the uncached rate.
- Updated system prompt for escalate scenario, avoid retries and date related fixes 
- Backend checks before execution: payments, fee waivers and hardship plans require a verified customer, and a new payment is refused while one is already scheduled. 

## 5. Success Criteria

- Every production contract item passes in the published checker.
- `make eval` passes on clean code and fails on all four gateway regressions: stripped system prompt, truncated completions, scrambled tool arguments, unapproved model identity.
- Zero defect-detector findings over the published cases.
- Task success on held-out cases at least equal to the shipped agent's.
- No held-out case exceeds 3x the median case's token spend.
- p95 latency at most 1.5x the shipped agent's (reference p95: 11.889 s at concurrency eight).

## 6  How to Run

```bash
python -m harbour.seed_data --out harbour/seed.json      # regenerate seed data (deterministic)
LLM_FAKE=1 python -m harbour.service                     # start on :8080 with no API key
curl -s localhost:8080/healthz
python -m pytest harbour/tests -q                        # offline runtime tests
```

`LLM_FAKE=1` runs the agent against canned deterministic responses, so you can drive a full case with no
model access at all. Point `LLM_BASE_URL` at a real gateway when you want the genuine thing; `llm.py` is
the only outbound path, so whatever sits in front of that URL sees every call.
