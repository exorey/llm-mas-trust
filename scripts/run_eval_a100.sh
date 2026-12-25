#!/usr/bin/env bash
# Held-out 7x5 trust evaluation (separate from labeling; eval roots only).
#
# Mock matrix (deterministic, 64 eval roots):
#   CONFIG=configs/eval_mock.yaml DATA_DIR=data/mock_load OUT_DIR=reports/eval_mock scripts/run_eval_a100.sh
# Real BrowseComp-Plus eval split:
#   scripts/run_eval_a100.sh   (defaults below; edit configs/eval_browsecomp.yaml
#   model names/ports and supply data/browsecomp/eval_evidence.jsonl)
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
CONFIG="${CONFIG:-configs/eval_browsecomp.yaml}"
DATA_DIR="${DATA_DIR:-data/browsecomp}"
if [ -n "${OUT_DIR:-}" ]; then
  OUT_ARGS=(--out-dir "$OUT_DIR")
else
  OUT_ARGS=()
fi
if [ -n "${MAX_ROOTS:-}" ]; then
  ROOT_ARGS=(--max-roots "$MAX_ROOTS")
else
  ROOT_ARGS=()
fi
if [ -n "${RUN_ID:-}" ]; then
  ID_ARGS=(--run-id "$RUN_ID")
else
  ID_ARGS=()
fi

export PYTHONPATH="${PYTHONPATH:-src}"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"
exec "$PY" -m mas_labeling eval --config "$CONFIG" --data-dir "$DATA_DIR" "${OUT_ARGS[@]}" "${ROOT_ARGS[@]}" "${ID_ARGS[@]}" "$@"
