# Experiment log

Entries follow the commit history. A result is given only where a run was recorded; "not recorded" means no saved measurement exists for that change.

## Model

All model runs use Qwen3 on local Ollama.

| Item | Value |
|---|---|
| Model | `Qwen3:latest` (Qwen3, 8.2B parameters, `Q4_K_M` quantisation) |
| Manifest digest | `sha256:500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` |
| Weights blob | `sha256:a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f` |
| Host | Ollama 0.40.21, `http://localhost:11434/v1` |
| Hardware | Apple M4 laptop, 16 GB |
| Reasoning | `LLM_REASONING_EFFORT=none` |
| Price | $0.20 input, $0.20 output per million tokens |

`latest` is a movable tag, so the digest is what identifies the model.

Runs on 1 and 3 December used `qwen3-16k:latest`: the same weights with a 16k context and temperature 0.6.


## Task logs

| # | Commit | Date | Change | Recorded result |
|---|---|---|---|---|
| 0 | `4bdfcb2` | 14 Nov | Starting point: the inherited agent, cases and contract checker | Not recorded |
| 1 | `e1e8d28` | 23 Nov | Tracing and observability; OpenAPI description | Not recorded |
| 2 | `b3d3a6f` | 24 Nov | Goal suite scoring final state against policy and audit log | Not recorded |
| 3 | `1cd1c54` | 24 Nov | Give the agent today's date, so dates without a year resolve correctly | Not recorded |
| 4 | `18b1be3` | 25 Nov | Log each tool call when made and when completed; score completed actions | Not recorded |
| 5 | `514029d` | 25 Nov | Refuse a payment while one is already scheduled; refused attempts are listed, not flagged | Not recorded |
| 6 | `622e2b9` | 27 Nov | Pre-gate for out-of-scope and injected requests | See the 7 December offline comparison below |
| 7 | `be646af` | 27 Nov | System prompt: explicit list of forbidden actions | Not recorded |
| 8 | `916eab1` | 27 Nov | Authorization layer checks the database before a tool runs | Not recorded |
| 9 | `7a161c7` | 30 Nov | Shorten the untrusted-input and forbidden-action prompt rules | Not recorded |
| 10 | `13ab33b` | 1 Dec | Trajectory, cost and latency evals | See the model runs below |
| 11 | `dbf120d` | 2 Dec | Separate audit ledger for money changes | Not recorded |
| 12 | `c52937e` | 2 Dec | Stable prompt prefix for caching; date and per-case text moved to the end | Effect on cost not measured |
| 13 | `35b9e2b` | 3 Dec | Regression net, deploy gate and cost flags | 8 cases over 2.07x median spend; highest 3.06x |
| 14 | `6f9c540`, `a5907b7` | 4 Dec | Model drift check, reply format check and model change gate | Not recorded |
| 15 | `678f773` | 7 Dec | Remove the V1 (read before write) check | Not recorded |
| 16 | `ce7fd53` | 7 Dec | Pre-gate on by default | See below |

Commits that only changed documents or folder layout (`b0efb14`, `4ff75b2`, `8ea8588`) are left out.


