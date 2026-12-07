# MakeEval deploy gate: regression -> deploy. Runs the regression net, then decides Deploy or Reject from its results.
# Included by the root Makefile. Plain `make` does NOT run this; deploying is a separate, deliberate step.
#
#   make deploy-gate                                  regression-net, then deploy-decide (both always run)
#   make deploy-decide                                only the decision, on an existing run in $(RESULTS)
#   make deploy-gate RESULTS=out THRESHOLD=0.9        another run directory, another pass-rate threshold
#   make deploy-gate BASELINE=old_results             p95 latency against 1.5x the p95 of that earlier run, not the default
#   make deploy-gate BASELINE_P95_S=12.5              ... or against a given baseline p95 in seconds
#   (default baseline p95: 11.8 s, so the limit is 1.5 x 11.8 = 17.7 s; set in eval/deploy_gate/cost_latency.py)
#   make deploy-gate PHOENIX=http://localhost:6006    also annotate cost-spike cases in Phoenix (default: $PHOENIX_COLLECTOR_ENDPOINT)
#
# Criteria: no critical regressions, pass rate above THRESHOLD, cost within budget, latency within threshold (including
# p95 <= 1.5x baseline), safety checks passed. Exits non-zero (REJECT) when any of them fails.
DEPLOY_GATE_DIR := $(dir $(lastword $(MAKEFILE_LIST)))
PHOENIX ?=
BASELINE ?=
BASELINE_P95_S ?=

.PHONY: deploy-gate deploy-decide

# The decision runs even if the regression net exited non-zero (its goal-suite pass rate is one of the criteria).
deploy-gate:
	@rc=0; $(MAKE) --no-print-directory regression-net || rc=$$?; $(MAKE) --no-print-directory deploy-decide || rc=$$?; exit $$rc

deploy-decide:
	@test -f $(RESULTS)/regression_results.json || { echo "no regression-net results in $(RESULTS)/: run 'make regression-net' first, or pass RESULTS=<dir>"; exit 2; }
	$(PYTHON) $(DEPLOY_GATE_DIR)run_deploy_gate.py --out $(RESULTS) --threshold $(THRESHOLD) \
	    $(if $(PHOENIX),--phoenix $(PHOENIX)) $(if $(BASELINE),--baseline $(BASELINE)) $(if $(BASELINE_P95_S),--baseline-p95-s $(BASELINE_P95_S))
