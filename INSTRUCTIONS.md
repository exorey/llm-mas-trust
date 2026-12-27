# Deploy & Run — mas-labeling (8 x A100 80GB)

## 1. Environment

```bash
pip install 'transformers>=4.44,<5.0' 'huggingface-hub>=0.25,<2.0'
pip install -r requirements.txt
pip install 'vllm>=0.6'          # separately, on the GPU host
```

> `transformers` MUST be 4.x. Version 5.x removes `all_special_tokens_extended`
> and breaks vLLM's tokenizer loading. `huggingface-hub` MUST be <2.0 or
> `litellm`/`datasets` break.

Copy `.env.example` if needed or export variables in your shell; the run
launcher sources `.env` when present.

## 2. Prepare data (needs internet + HF_TOKEN)

```bash
scripts/prepare_browsecomp.sh
```

Downloads + decrypts the 830 BrowseComp-Plus questions, builds the SQLite FTS5
corpus. Output goes to `data/browsecomp/` (gitignored).

## 3. Serve vLLM replicas (separate terminal / screen)

`MODEL` and `TP_SIZE` are required; there is no implicit model or TP default.

```bash
# 1 replica x 8 GPUs
MODEL=/path/to/checkpoint TP_SIZE=8 scripts/serve_vllm_pool.sh
# 2 replicas x 4 GPUs
MODEL=/path/to/checkpoint TP_SIZE=4 scripts/serve_vllm_pool.sh
# 4 replicas x 2 GPUs
MODEL=/path/to/checkpoint TP_SIZE=2 scripts/serve_vllm_pool.sh
# 8 replicas x 1 GPU
MODEL=/path/to/checkpoint TP_SIZE=1 scripts/serve_vllm_pool.sh
```

`REPLICAS` is derived as `NUM_GPUS // TP_SIZE` (`NUM_GPUS=8` by default;
override `NUM_GPUS`, `GPU_IDS`, `REPLICAS`, `BASE_PORT`, `LOG_DIR`, etc.).
Replica `i` gets its own `CUDA_VISIBLE_DEVICES` and `BASE_PORT+i`. The script
waits for every replica to pass `GET /v1/models`, prints
`VLLM_BASE_URLS=http://127.0.0.1:8000/v1,...`, writes
`logs/vllm/endpoints.txt`, and stops all replicas on exit. Logs are in
`logs/vllm/`.

If startup hangs >20 min, check the replica logs — likely cause is
`transformers>=5`. `scripts/serve_vllm_a100.sh` remains as a single-replica
wrapper (`MODEL=/path/... TP=2` etc.).

## 4. Configure endpoints and preflight

Shipped BrowseComp configs contain no hardcoded model or URL. Set:

```bash
export MODEL_ID=/path/to/checkpoint
export SCREENING_MODEL_ID=/path/to/screening-checkpoint   # only for screen cascade
export VLLM_BASE_URLS=http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1,http://127.0.0.1:8002/v1,http://127.0.0.1:8003/v1
export VLLM_API_KEY=EMPTY
```

Optionally use the example 8-GPU deployment overlay
(`configs/deploy/a100_8gpu.yaml`: 32 workers, pooled endpoints, per-replica
concurrency, lease and SQLite busy timeout; edit or copy it for your topology).
Every overlay value is operational (runtime hash) and can change on resume.

Preflight every replica URL (`/v1/models`, HTTP status, latency, and served
model names vs the models used by the active roles; the screening model is
also required when `cascade.mode: screen`):

```bash
PYTHONPATH=src .venv/bin/python -m mas_labeling check-endpoints \
  --config configs/browsecomp_strict_a100.yaml \
  --deploy configs/deploy/a100_8gpu.yaml
```

Then check projection feasibility:

```bash
PYTHONPATH=src .venv/bin/python -m mas_labeling project \
  --config configs/browsecomp_strict_a100.yaml --data-dir data/browsecomp
```

## 5. Run the labeling pipeline

```bash
# single process with run.workers async root loops across all replicas
DEPLOY=configs/deploy/a100_8gpu.yaml scripts/run_labeling_a100.sh
```

Resume is the default (reuses cached LLM calls + completed nodes). Changing
runtime settings (endpoints, workers, concurrency, rate limits, timeouts,
retries, operational caps, `storage.busy_timeout`, paths) is allowed and logged
as `runtime_config_changed`; changing scientific settings (sampling, dedup,
model identity/decoding/prices, tool semantics, split, cascade) or
`run.shard_count` is refused with `RunManifestMismatch`. Run manifests are
schema v2 (`science_hash` + `runtime_hash`); a run directory created by the
older combined-hash manifest is also refused — restart it with `FRESH=1`.
`SHARDS="0,1"` is only needed for horizontal multi-process scaling.

## 6. Export SFT examples (after labeling completes)

```bash
scripts/export_sft.sh
```

## 7. Held-out evaluation (optional)

```bash
scripts/run_eval_a100.sh
```

## 8. Status check (any time)

```bash
PYTHONPATH=src .venv/bin/python -m mas_labeling status --run-dir runs/<run-name>
```

`status` includes `science_hash`, `runtime_hash` and `shard_count`.

## Quick reference

| Step | Command |
|------|---------|
| Install | `pip install -r requirements.txt` + `pip install 'vllm>=0.6'` |
| Data | `scripts/prepare_browsecomp.sh` |
| Serve | `MODEL=... TP_SIZE=2 scripts/serve_vllm_pool.sh` |
| Preflight | `python -m mas_labeling check-endpoints --config ... [--deploy ...]` |
| Run | `DEPLOY=configs/deploy/a100_8gpu.yaml scripts/run_labeling_a100.sh` |
| Export | `scripts/export_sft.sh` |
| Eval | `scripts/run_eval_a100.sh` |
