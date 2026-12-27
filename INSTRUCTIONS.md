# Run instructions: mas-labeling

## 1. Environment

```bash
pip install -r requirements.txt
pip install 'vllm>=0.6'               # GPU host
```

Keep `transformers` 4.x (5.x breaks vLLM tokenizer loading) and
`huggingface-hub` below 2.0. Copy `.env.example` to `.env` and edit;
`scripts/run_labeling_pool.sh` sources `.env` when present.

## 2. Data

```bash
scripts/prepare_browsecomp.sh        # 830 BrowseComp-Plus questions to data/browsecomp (gitignored)
```

## 3. Serve replicas (separate terminal)

`MODEL` and `TP_SIZE` are required. `REPLICAS = NUM_GPUS // TP_SIZE` (8 default).

```bash
MODEL=/path TP_SIZE=2 scripts/serve_vllm_pool.sh    # 4 replicas, ports 8000 8001 8002 8003
MODEL=/path TP_SIZE=4 scripts/serve_vllm_pool.sh    # 2 replicas
MODEL=/path TP_SIZE=8 scripts/serve_vllm_pool.sh    # 1 replica
MODEL=/path TP_SIZE=1 scripts/serve_vllm_pool.sh    # 8 replicas
```

Waits for every replica to pass `GET /v1/models`, prints `VLLM_BASE_URLS=...`,
writes `logs/vllm/endpoints.txt`, stops all replicas on exit.
`scripts/serve_vllm_one.sh` is the single-replica wrapper.

## 4. Preflight

Set `MODEL_ID`, `SCREENING_MODEL_ID` (only for `cascade.mode: screen`),
`VLLM_BASE_URLS` (match pool output), `VLLM_API_KEY=EMPTY`.

```bash
PYTHONPATH=src .venv/bin/python -m mas_labeling check-endpoints \
  --config configs/browsecomp_strict.yaml --deploy configs/deploy/8gpu.yaml
PYTHONPATH=src .venv/bin/python -m mas_labeling project \
  --config configs/browsecomp_strict.yaml --data-dir data/browsecomp
```

Exits 1 unless every replica is ok and served model names match the models used
by active roles (screening included when `cascade.mode: screen`).

## 5. Run

```bash
DEPLOY=configs/deploy/8gpu.yaml scripts/run_labeling_pool.sh
```

The example overlay: 32 workers, pooled endpoints (96 in-flight per replica,
256 overall; roles 64/96/256/64), lease 600s, busy timeout 60s. All runtime.

Resume is the default (cached calls and completed nodes reused). Runtime
changes (endpoints, workers, concurrency, rate limits, timeouts, caps, busy
timeout, paths) are allowed and logged as `runtime_config_changed`. Science
changes (sampling, dedup, model identity/decoding/prices, tool semantics,
split, cascade) or `run.shard_count` are refused. Old combined-hash run
directories are also refused: restart with `FRESH=1`. `SHARDS="0,1"` only for
multi-process scaling.

## 6. After

```bash
scripts/export_sft.sh                              # SFT role examples
scripts/run_eval_pool.sh                           # held-out eval (optional)
PYTHONPATH=src .venv/bin/python -m mas_labeling status --run-dir runs/<run>
```

## Quick reference

| Step | Command |
|------|---------|
| Install | `pip install -r requirements.txt` + `pip install 'vllm>=0.6'` |
| Data | `scripts/prepare_browsecomp.sh` |
| Serve | `MODEL=... TP_SIZE=2 scripts/serve_vllm_pool.sh` |
| Preflight | `python -m mas_labeling check-endpoints --config ... [--deploy ...]` |
| Run | `DEPLOY=configs/deploy/8gpu.yaml scripts/run_labeling_pool.sh` |
| Export | `scripts/export_sft.sh` |
| Eval | `scripts/run_eval_pool.sh` |
