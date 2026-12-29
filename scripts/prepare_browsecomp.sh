#!/usr/bin/env bash
# Download + decrypt the official 830 BrowseComp-Plus questions (pinned rev),
# freeze the 80/20 split, and build the SQLite document corpus from the pinned
# 100,195-document corpus revision.
#
# Requirements: huggingface_hub, pyarrow, datasets; internet access to
# huggingface.co (optionally HF_TOKEN for higher download limits).
#
# The decrypted questions/answers are benchmark data (canary): the prepared
# data/browsecomp directory and data/cache are private.  Never commit or
# publish them.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
DATA_DIR="${DATA_DIR:-data/browsecomp}"
CACHE_DIR="${DATA_DIR}/cache"
PRIVATE_CACHE="${PRIVATE_CACHE:-${CACHE_DIR}/questions.decrypted.jsonl}"
SALT="${SALT:-browsecomp-plus-labeling-v1}"
EVAL_FRACTION="${EVAL_FRACTION:-0.2}"
PYTHONPATH="${PYTHONPATH:-src}"

mkdir -p "$DATA_DIR" "$CACHE_DIR"

echo "[1/2] Fetching + decrypting official BrowseComp-Plus questions -> ${DATA_DIR}" >&2
PYTHONPATH="$PYTHONPATH" "$PY" -m mas_labeling prepare-browsecomp \
  --out "$DATA_DIR" \
  --eval-fraction "$EVAL_FRACTION" \
  --salt "$SALT" \
  --cache "$PRIVATE_CACHE" \
  "$@"

echo "[2/2] Building SQLite document corpus -> ${DATA_DIR}/corpus.sqlite3 (streaming 7 parquet shards)" >&2
PYTHONPATH="$PYTHONPATH" "$PY" -m mas_labeling build-corpus \
  --out "${DATA_DIR}/corpus.sqlite3" \
  --browsecomp

echo "Done. Put the public qrels (qrel_golds.txt, qrel_evidence.txt) into ${DATA_DIR}/qrels/." >&2
echo "Next: evaluate projection with" >&2
echo "  PYTHONPATH=src $PY -m mas_labeling project --config configs/browsecomp_strict.yaml --data-dir ${DATA_DIR}" >&2
