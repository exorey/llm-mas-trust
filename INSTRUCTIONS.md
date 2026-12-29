# Deploy: mas-labeling

Requirements: Linux host, Python >= 3.11, GPU node for local vLLM, shared storage for `HF_HOME`.

## 1. Setup (login node)

```bash
git clone <repo> mas-labeling && cd mas-labeling
export HF_HOME="$SCRATCH/hf"          # shared path visible on GPU nodes
scripts/setup_cluster.sh
```

Creates `.venv`, installs dependencies and `vllm`, caches `mistralai/mistral-small-3.2-24b-instruct`. Safe to rerun.

## 2. Data and qrels

```bash
# skip if data/browsecomp is already copied from another machine
scripts/prepare_browsecomp.sh

mkdir -p data/browsecomp/qrels
curl -fL -o data/browsecomp/qrels/qrel_golds.txt \
  https://raw.githubusercontent.com/texttron/BrowseComp-Plus/main/topics-qrels/qrel_golds.txt
curl -fL -o data/browsecomp/qrels/qrel_evidence.txt \
  https://raw.githubusercontent.com/texttron/BrowseComp-Plus/main/topics-qrels/qrel_evidence.txt
```

Required files: `data/browsecomp/roots.jsonl`, `gold.jsonl`, `corpus.sqlite3`, `qrels/qrel_golds.txt`, `qrels/qrel_evidence.txt`.

## 3. Run (GPU node or GPU job)

Small check:

```bash
export HF_HOME="$SCRATCH/hf"
RUN_DIR=runs/cluster-smoke MAX_ROOTS=1 FRESH=1 \
  scripts/run_cluster.sh configs/browsecomp_strict.yaml
```

Full run:

```bash
export HF_HOME="$SCRATCH/hf"
RUN_DIR=runs/browsecomp-strict-10000 \
  scripts/run_cluster.sh configs/browsecomp_strict.yaml
```

`run_cluster.sh` checks config/data/qrels, starts vLLM, runs `check-endpoints` and `project`, runs selection, stops vLLM on exit.

Defaults: `DEPLOY=configs/deploy/8gpu.yaml`, `DATA_DIR=data/browsecomp`, `RUN_DIR=runs/browsecomp-strict-10000`, `MODEL_ID` from setup, `TP_SIZE=2`. Override with environment variables: `DEPLOY`, `DATA_DIR`, `RUN_DIR`, `MODEL_ID`, `MODEL`, `TP_SIZE`, `NUM_GPUS`, `MAX_ROOTS`, `FRESH`, `SHARDS`.

On Slurm, run the same commands inside the allocated GPU job.

## 4. Resume

Rerun the same command without `FRESH=1`. Completed nodes and cached calls are reused. Do not change scientific settings in the config.

## 5. Results

Outputs in `RUN_DIR`: `report.json`, `report.md`, `export/`.

```bash
RUN_DIR=runs/browsecomp-strict-10000 scripts/export_sft.sh
PYTHONPATH=src .venv/bin/python -m mas_labeling status --run-dir runs/browsecomp-strict-10000
```

SFT examples: `runs/browsecomp-strict-10000/sft/`.
