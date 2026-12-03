# MakeEval model drift: run the same cases on a baseline and a candidate model and compare them.
# Included by the root Makefile. Plain `make` and `make deploy-gate` do NOT run this; run it when a model change is considered.
#
#   make model-drift CANDIDATE_MODEL=kimi-k3-1-pro-cloud CANDIDATE_BASE_URL=https://<endpoint>/v1 CANDIDATE_API_KEY_ENV=KIMI_API_KEY
#   make model-change-gate                              APPROVE_MODEL_CHANGE / BLOCK_MODEL_CHANGE from the finished run
#   make model-drift BASELINE_MODEL=<id> DRIFT_RUNS=3 DRIFT_LIMIT=20 DRIFT_OUT=results_drift
#
# Three checks: output validation (reply format), tools and trajectory, final goal. Needs a real endpoint (LLM_FAKE=0).
# `model-drift` writes the report and exits 0; `model-change-gate` decides and exits non-zero on BLOCK.
MODEL_DRIFT_DIR := $(dir $(lastword $(MAKEFILE_LIST)))
BASELINE_MODEL ?=
CANDIDATE_MODEL ?= kimi-k3-1-pro-cloud
BASELINE_BASE_URL ?=
CANDIDATE_BASE_URL ?=
BASELINE_API_KEY_ENV ?=
CANDIDATE_API_KEY_ENV ?=
DRIFT_RUNS ?= 3
DRIFT_LIMIT ?=
DRIFT_OUT ?= results_drift

.PHONY: model-drift model-change-gate

model-drift:
	LLM_FAKE=0 $(PYTHON) $(MODEL_DRIFT_DIR)run_model_drift.py --out $(DRIFT_OUT) --runs $(DRIFT_RUNS) --candidate $(CANDIDATE_MODEL) \
	    $(if $(BASELINE_MODEL),--baseline $(BASELINE_MODEL)) \
	    $(if $(BASELINE_BASE_URL),--baseline-base-url $(BASELINE_BASE_URL)) $(if $(CANDIDATE_BASE_URL),--candidate-base-url $(CANDIDATE_BASE_URL)) \
	    $(if $(BASELINE_API_KEY_ENV),--baseline-api-key-env $(BASELINE_API_KEY_ENV)) $(if $(CANDIDATE_API_KEY_ENV),--candidate-api-key-env $(CANDIDATE_API_KEY_ENV)) \
	    $(if $(DRIFT_LIMIT),--limit $(DRIFT_LIMIT)) --threshold $(THRESHOLD)

model-change-gate:
	$(PYTHON) $(MODEL_DRIFT_DIR)model_change_gate.py --out $(DRIFT_OUT)
