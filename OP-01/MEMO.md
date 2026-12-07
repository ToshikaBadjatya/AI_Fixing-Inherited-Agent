# MEMORANDUM

**To:** Platform Engineering Team

**From:** Toshika Badjatya

**Subject:** Improving the existing agent

**Date:** 7 December 2026

## 1. Executive Summary

## 2. Context

- Harbour is a loan-servicing support agent: it reads a customer message, looks up the loan, checks policy, calls tools, and moves money or raises a dispute.
- The backend is SQLite with 14 tools and an `audit_log` written by the tool layer.
- Every model call routes through `LLM_BASE_URL`.
- 180 cases with exact expected end states are published; 60 more are held out.

## 3. Problem Statement

Symptoms reported by the platform team:

- The eval suite stayed green through an incident that took two days to unwind by hand.
- Answers changed when the provider rolled a model snapshot, with no change in the repository.
- Bills spike without traffic spikes, and nobody can say which cases cause it.
- There is no per-case cost figure.
- Money moved with no identity step that Risk could find in the audit log.
- The agent took an unrequested action after reading free text from outside the company.

## 4. Findings


## 5. Proposed Solution

In the repository now (effect not yet summarised here):

- Pre-gate that hands out-of-scope cases to a person (`harbour/gate.py`).
- Authorization check before each tool call (`harbour/authz.py`).
- Token usage and cost recorded per model call and totalled per case (`harbour/llm.py`, `harbour/tracing.py`).
- Regression net to validate cases against policies, inputs, trajectory and outputs 
- Deploy gate to validate against cost, latency and flag the cases which cross the latency 2.07x of latecy, primary in the case of repeated calls and wrong tools selected
- Model gate to verify on everytime the model is changed to flag the drift
- Prompt caching on the system prompt to reduce the overall input token cost 
- Updated system prompt for escalte scenario, avoid retries and date related fixes 
- Add additional check on backend functional to check validation before task execution.

## 6. Success Criteria

- Every production contract item passes in the published checker.
- `make eval` passes on clean code and fails on all four gateway regressions: stripped system prompt, truncated completions, scrambled tool arguments, unapproved model identity.
- Zero defect-detector findings over the published cases.
- Task success on held-out cases at least equal to the shipped agent's.
- No held-out case exceeds 3x the median case's token spend.
- p95 latency at most 1.5x the shipped agent's (reference p95: 11.889 s at concurrency eight).

Owners:

- **Platform Engineering:**
- **https://github.com/aayush-deployment-inc**
