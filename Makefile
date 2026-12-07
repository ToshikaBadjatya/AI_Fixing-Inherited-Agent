# Eval entry points. `make` / `make eval` runs the regression net only: it runs every published case through the agent
# and evaluates what the agent did (eval/regression_net/MakeEval_regression_net.mk). Deploying is a separate, deliberate
# step: `make deploy-gate` (eval/deploy_gate/MakeEval_deploy_gate.mk) runs regression -> deploy and decides Deploy or Reject.
# Writes results/results.json, results/eval_report.json (also ./eval_report.json) and results/regression_*.json; the
# deploy gate adds results/deploy_*.json. Calls the real model at LLM_BASE_URL (default: Qwen3 on local Ollama);
# `make eval-fake` runs offline. Exits non-zero when the goal-suite pass rate is below THRESHOLD.

# Same local defaults as scripts/reproduce.sh. Anything already set (for example by the contract checker) wins.
export LLM_FAKE ?= 0
ifndef LLM_BASE_URL
export LLM_REASONING_EFFORT ?= none
endif
export LLM_BASE_URL ?= http://localhost:11434/v1
export LLM_API_KEY ?= ollama
export LLM_MODEL ?= Qwen3:latest

PYTHON ?= python3
RESULTS ?= results
THRESHOLD ?= 0.9

.DEFAULT_GOAL := eval

.PHONY: eval eval-fake eval-real

eval: regression-net

eval-fake:
	LLM_FAKE=1 $(MAKE) eval

eval-real:
	LLM_FAKE=0 $(MAKE) eval

include eval/regression_net/MakeEval_regression_net.mk
include eval/deploy_gate/MakeEval_deploy_gate.mk
include eval/model_drift/MakeEval_model_drift.mk
