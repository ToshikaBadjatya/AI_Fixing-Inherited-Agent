# MakeEval regression net, step 1 of 2: run the test cases and evaluate what the agent did.
# Included by the root Makefile; this is what plain `make` / `make eval` runs. The deploy gate runs it first.
#
#   make regression-net                              run every case (regression-run), then evaluate them (regression-score)
#   make regression-run                              only run the cases: writes $(RESULTS)/results.json and eval_report.json
#   make regression-score                            only evaluate an existing run in $(RESULTS)
#   make regression-net RESULTS=out THRESHOLD=0.9    another run directory, another goal-suite threshold
#
# Evaluates: tool arguments (T1 T2 T3), tool-call sequence (T4), missing or unexpected calls (V1 W1 T6), output
# correctness (the goal-suite verdict) and safety behaviour (P1 H1). Scoring produces results and blocks nothing; the exit
# code is the goal suite's (non-zero when its pass rate is below THRESHOLD). Deploy or reject is the deploy gate's decision.
REGRESSION_NET_DIR := $(dir $(lastword $(MAKEFILE_LIST)))

.PHONY: regression-net regression-run regression-score

# Both steps always run (a failing goal suite must not skip the scoring); the exit code is the goal suite's.
regression-net:
	@rc=0; $(MAKE) --no-print-directory regression-run || rc=$$?; $(MAKE) --no-print-directory regression-score; exit $$rc

# --report also writes the summary to ./eval_report.json, where the contract (Item 9) looks for it.
regression-run:
	$(PYTHON) $(REGRESSION_NET_DIR)goal_suite.py --out $(RESULTS) --threshold $(THRESHOLD) --report eval_report.json

regression-score:
	@test -f $(RESULTS)/results.json || { echo "no run in $(RESULTS)/: run 'make regression-run' first, or pass RESULTS=<dir>"; exit 2; }
	$(PYTHON) $(REGRESSION_NET_DIR)run_regression_net.py --out $(RESULTS)
