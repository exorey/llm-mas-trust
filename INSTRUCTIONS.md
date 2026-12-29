# Run instructions: mas-labeling

## 1. Environment

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# only for local GPU serving (option A below):
pip install 'vllm>=0.6'
```

Keep `transformers` 4.x (5.x breaks vLLM tokenizer loading) and
`huggingface-hub` below 2.0. Copy `.env.example` to `.env` and edit;
`scripts/run_labeling_pool.sh` sources `.env` as defaults (values already
set in the environment win).

## 2. Data and qrels (required for role routing)

```bash
scripts/prepare_browsecomp.sh        # roots/gold/corpus to data/browsecomp (gitignored)
```

Role document routing needs the public qrels. Put both files here:

```text
data/browsecomp/qrels/qrel_golds.txt
data/browsecomp/qrels/qrel_evidence.txt
```

The shipped `configs/browsecomp_*.yaml` already set
`data.qrels_dir: data/browsecomp/qrels`. A run with a configured qrels dir
refuses to start if either file is missing. Without qrels no documents reach
the orchestrator or subagent, so this is mandatory for the real selection run.

## 3. Model endpoint (choose one)

Both options serve one model for every role. `MODEL_ID` must equal the model
id returned by `GET /v1/models`.

**A. Local vLLM pool (multi-GPU host), deploy overlay `configs/deploy/8gpu.yaml`.**

```bash
MODEL=/path TP_SIZE=2 scripts/serve_vllm_pool.sh    # 4 replicas, ports 8000 8001 8002 8003
```

`MODEL` and `TP_SIZE` are required; `REPLICAS = NUM_GPUS // TP_SIZE` (8 GPUs
by default). The script prints `VLLM_BASE_URLS=...`, writes
`logs/vllm/endpoints.txt`, stops all replicas on exit. Set in `.env`:
`MODEL_ID`, `VLLM_BASE_URLS`, `VLLM_API_KEY=EMPTY`,
`DEPLOY=configs/deploy/8gpu.yaml`.

**B. OpenAI-compatible gateway (no local serving), deploy overlay `configs/deploy/routerai.yaml`.**

Set in `.env`: `MODEL_ID`, `ROUTERAI_BASE_URLS`, `ROUTERAI_API_KEY`,
`VLLM_API_KEY` (same key; the config models read it) and
`DEPLOY=configs/deploy/routerai.yaml`. Do not run `serve_vllm_pool.sh`.

## 4. Preflight

Gateway example (replace `--deploy` with `configs/deploy/8gpu.yaml` for local
vLLM):

```bash
set -a; . ./.env; set +a
PYTHONPATH=src .venv/bin/python -m mas_labeling check-endpoints \
  --config configs/browsecomp_strict.yaml --deploy configs/deploy/routerai.yaml
PYTHONPATH=src .venv/bin/python -m mas_labeling project \
  --config configs/browsecomp_strict.yaml --data-dir data/browsecomp
```

`check-endpoints` exits 1 unless every active role maps to an ok replica and
the served model names match. `project` must return `PASS_ANALYTIC`.

## 5. Run the selection pipeline

```bash
CONFIG=configs/browsecomp_strict.yaml \
DEPLOY=configs/deploy/routerai.yaml \
DATA_DIR=data/browsecomp \
RUN_DIR=runs/browsecomp-strict-10000 \
scripts/run_labeling_pool.sh
```

For a first small check add `MAX_ROOTS=4 FRESH=1`; for the full run leave
`MAX_ROOTS` unset. If `.env` contains `MAX_ROOTS`/`FRESH`, override them on
the command line (`MAX_ROOTS= FRESH=0`) or remove them from `.env`.

Runtime changes (endpoints, workers, concurrency, rate limits, timeouts,
caps, busy timeout, paths) are allowed on resume and logged as
`runtime_config_changed`. Science changes (sampling, dedup, model
identity/decoding/prices, qrels/data paths, split, cascade) or
`run.shard_count` are refused. Resume is the default (cached calls and
completed nodes reused); use `FRESH=1` to start over. `SHARDS="0,1"` only for
multi-process scaling.

## 6. After

```bash
scripts/export_sft.sh                              # SFT role examples
PYTHONPATH=src .venv/bin/python -m mas_labeling status --run-dir runs/browsecomp-strict-10000
```

## Quick reference

| Step | Command |
|------|---------|
| Install | `pip install -r requirements.txt` (+ `pip install 'vllm>=0.6'` for local GPU) |
| Data | `scripts/prepare_browsecomp.sh` + qrels in `data/browsecomp/qrels/` |
| Serve (local only) | `MODEL=... TP_SIZE=2 scripts/serve_vllm_pool.sh` |
| Preflight | `python -m mas_labeling check-endpoints --config ... --deploy ...` |
| Projection | `python -m mas_labeling project --config ... --data-dir data/browsecomp` |
| Run | `scripts/run_labeling_pool.sh` (with `CONFIG`, `DEPLOY`, `DATA_DIR`, `RUN_DIR`) |
| Export | `scripts/export_sft.sh` |
