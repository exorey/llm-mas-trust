# mas-labeling

Strict dialog-trace selection for multi-agent research: labeling, SFT role
export, held-out trust evaluation. One `mas_labeling run` drives several async
root loops over a pool of vLLM replicas; `--shards` stays for horizontal
scaling.

Run instructions (serve, preflight, launch, resume rules) are in
`INSTRUCTIONS.md`. 

## Config model

- Science config (`configs/*.yaml`): sampling and gates, dedup, model identity
  and prices, decoding, prompts and tokenizer, tool semantics, split and
  cascade. Changing these in an existing run directory is refused.
- Deploy overlay (`--deploy`, example `configs/deploy/8gpu.yaml`): endpoints,
  workers, concurrency, rate limits, timeouts, retry caps, `storage.busy_timeout`.
  Changing these on resume is allowed and recorded as `runtime_config_changed`.
- `run.shard_count` is checked on its own on resume: changing the frozen shard
  partition is refused.
- Manifests are schema v2 (`science_hash` + `runtime_hash`). Old combined-hash
  run directories are refused on resume; start them with `FRESH=1`.
- YAML strings expand `${VAR}` and `${VAR:-default}` (empty variable uses the
  default). Shipped configs use `MODEL_ID`, `SCREENING_MODEL_ID` (only when
  `cascade.mode: screen`), `VLLM_BASE_URLS` and `VLLM_API_KEY`; no model name is
  hardcoded in pipeline defaults.

## What the parameters mean

- `sampling.K` / `sampling.N`: solver samples per node. K is the strong-solver
  baseline pass, N the candidate pass. Child nodes inherit the parent
  candidate `n_post` as their baseline, so each child costs only `K*N` new
  solver samples (no resampling).
- `sampling.tau`: shared temperature that role `temperature` falls back to.
- `sampling.alpha`, `sampling.p_min`, `sampling.p_stop`, `sampling.eps_ig`,
  `sampling.delta_tie`: gate math. Strict gate `p_min=0.6`, `alpha=0.5`.
  `accuracy_first` is a config choice, never a code default. No softened gates
  for SFT data.
- `sampling.M_max`, `sampling.D_max`, `sampling.B`, `gate_mode`,
  `early_stop_infeasible`: width ceiling, depth ceiling, per-root budget, gate
  variant, exact early stop when no `n_post` in 0..K can pass.
- `llm.endpoints.<name>`: one registry entry per replica set with `base_urls`,
  `api_key_env`, optional `max_concurrency` (caps in-flight requests per
  replica, shared across roles; default `llm.max_concurrency`). Resolution per
  request: role `endpoint`, then role `base_urls`, then role `base_url`, then
  `llm.default_endpoint`.
- Routing picks the least-inflight replica (round-robin on ties) and fails over
  excluding the last failed replica. Cache keys ignore which replica served.
- `llm.role_concurrency`: per-role in-flight cap; unlisted roles fall back to
  `llm.max_concurrency`.
- `models.default` plus role blocks: roles override only deltas. An explicit or
  implicit judge gets `max_tokens=64` and `temperature=0` (a warm orchestrator
  never leaks its temperature into the judge). The judge cache key includes
  `max_tokens` and `temperature`.
- `tools.*` (`top_k`, `max_top_k`, `snippet_chars`, `snippet_tokens`,
  `min_read_chars`, `read_chars`, `max_search_terms`, `max_tool_rounds`,
  `finalize_grace_steps`, optional H0 `flat_score_fanout` / `fanout_top_k` /
  `flat_score_window` / `flat_score_epsilon` / `read_zero_offset_tail_chars`):
  all in the science hash; payload and observation shaping knobs are also in the
  tool-cache key; only `tools.db_path` and `tools.cache` are runtime.
- `run.workers`: number of async root loops in the single process. `run.claim_lease_seconds`,
  `storage.busy_timeout`: runtime only.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
