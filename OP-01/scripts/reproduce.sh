#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

# Local defaults: Ollama's OpenAI-compatible endpoint and the Qwen3 model.
# Anything already exported (for example by the contract checker's gateway) wins.
# Qwen3 thinks for a long time by default; switch that off, but only when we are
# talking to the local Ollama default (other gateways may reject the field).
if [ -z "${LLM_BASE_URL:-}" ]; then
  export LLM_REASONING_EFFORT="${LLM_REASONING_EFFORT:-none}"
fi
# Send spans to a local Phoenix as well as traces/otlp.jsonl (needs the OTel packages from
# requirements.txt; without them export is skipped). Override or set empty to turn off.
export PHOENIX_COLLECTOR_ENDPOINT="${PHOENIX_COLLECTOR_ENDPOINT-http://localhost:6006}"
# Record prompts, replies and tool arguments on spans so Phoenix shows input/output.
# Local seed data is synthetic; set HARBOUR_TRACE_CONTENT=0 before running on real customers.
export HARBOUR_TRACE_CONTENT="${HARBOUR_TRACE_CONTENT-1}"
export LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:11434/v1}"
export LLM_API_KEY="${LLM_API_KEY:-ollama}"
export LLM_MODEL="${LLM_MODEL:-Qwen3:latest}"

exec "${PYTHON:-python3}" -m harbour.service
