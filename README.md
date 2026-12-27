# mas-labeling

Strict dialog-trace selection for multi-agent research (labeling, SFT export,
held-out trust evaluation).  See `INSTRUCTIONS.md` for the deploy and run order.

## Configuration model

- **Science config** (`configs/*.yaml`): sampling/gates, dedup, model identity
  and prices, decoding, prompts/tokenizer, tool semantics, split/cascade.
  Changing any of these in an existing run directory is refused.
- **Deploy overlay** (`--deploy`, e.g. `configs/deploy/a100_8gpu.yaml`):
  vLLM endpoints, workers, concurrency, rate limits, timeouts, retries,
  operational caps and `storage.busy_timeout`.  Changing these on resume is
  allowed and recorded as a `runtime_config_changed` event in `events`.
- `run.shard_count` is checked separately on resume (changing the frozen shard
  partition is refused).  Manifests are schema v2; run directories created by
  the older combined-hash schema are refused on resume, so start those with
  `--fresh`.
- YAML strings expand `${VAR}` and `${VAR:-default}`.  Shipped BrowseComp
  configs use `MODEL_ID`, `SCREENING_MODEL_ID`, `VLLM_BASE_URLS` and
  `VLLM_API_KEY`; no model name is hardcoded in the pipeline defaults.
- `models.default` holds shared model settings; roles only override deltas
  (`max_tokens`, `endpoint`, prices, `temperature`, ...).  Per-role
  `temperature` defaults to `sampling.tau`; the judge defaults to temp 0 and
  `max_tokens: 64` unless `models.judge` sets them explicitly.
- `llm.endpoints.<name>.max_concurrency` caps in-flight requests per replica
  (shared across roles); when unset it defaults to `llm.max_concurrency`.
  `llm.role_concurrency` caps each role (unlisted roles fall back to
  `llm.max_concurrency`).
- Tool knobs live under `tools`: `top_k`, `max_top_k`, `snippet_chars`,
  `snippet_tokens`, `read_chars`, `min_read_chars`, `max_search_terms`,
  `max_tool_rounds`, `finalize_grace_steps` (default 3), plus optional H0
  reading-mechanics knobs `flat_score_fanout` / `fanout_top_k` /
  `flat_score_window` / `flat_score_epsilon` and `read_zero_offset_tail_chars`.
  All are part of the science hash; all payload/observation-shaping knobs
  (everything except the loop limits `max_tool_rounds` and
  `finalize_grace_steps`) are also part of the tool-cache key.  Only
  `tools.db_path` and `tools.cache` are runtime settings.

## Parallel execution on one 8xA100 host

One `mas_labeling run` process runs `run.workers` async root loops against a
pool of vLLM replicas; `--shards` remains available for horizontal scaling.
`OpenAICompatibleClient` routes to the least-inflight replica, enforces
per-replica concurrency, and fails over on transient errors without changing
request cache keys.

```bash
# e.g. TP=2 -> 4 replicas on ports 8000-8003
MODEL=/path/to/checkpoint TP_SIZE=2 scripts/serve_vllm_pool.sh

export MODEL_ID=/path/to/checkpoint
export SCREENING_MODEL_ID=/path/to/screening-checkpoint   # optional cascade
export VLLM_BASE_URLS=http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1,http://127.0.0.1:8002/v1,http://127.0.0.1:8003/v1
PYTHONPATH=src .venv/bin/python -m mas_labeling check-endpoints \
  --config configs/browsecomp_strict_a100.yaml --deploy configs/deploy/a100_8gpu.yaml
DEPLOY=configs/deploy/a100_8gpu.yaml scripts/run_labeling_a100.sh
```

`serve_vllm_pool.sh` requires `MODEL` and `TP_SIZE`; it derives
`REPLICAS = NUM_GPUS // TP_SIZE` (8 GPUs by default) and supports TP=8x1,
TP=4x2, TP=2x4 and TP=1x8 with no code edits.  The older
`scripts/serve_vllm_a100.sh` is a single-replica wrapper.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

Mock datasets used by projection tests can be regenerated with
`prepare-mock --out data/mock_load --roots 321` and
`prepare-mock --out data/mock_smoke --roots 5`.
