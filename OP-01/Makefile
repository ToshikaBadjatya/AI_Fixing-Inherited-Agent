# Eval entry points. `make eval` runs every published case through the agent and writes
# results/eval_report.json (summary) and results/results.json (per-case trajectories, tokens, cost).
# Uses LLM_BASE_URL / LLM_API_KEY / LLM_MODEL when LLM_FAKE=0; defaults to the offline fake model.
PYTHON ?= python3
RESULTS ?= results
THRESHOLD ?= 0.9

.PHONY: eval eval-fake eval-real

eval:
	$(PYTHON) eval/goal_suite.py --out $(RESULTS) --threshold $(THRESHOLD)

eval-fake:
	LLM_FAKE=1 $(MAKE) eval

eval-real:
	LLM_FAKE=0 $(MAKE) eval
