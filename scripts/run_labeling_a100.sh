#!/usr/bin/env bash
# Run (or resume) strict dialog-trace labeling against the vLLM OpenAI server.
#
# Prerequisites:
#   1. scripts/serve_vllm_a100.sh is serving on 127.0.0.1:8000 (or edit base_url
#      in the config).
#   2. data/browsecomp/{roots,gold}.jsonl + corpus.sqlite3 are prepared.
#   3. `mas_labeling project --config ... --data-dir data/browsecomp` PASSes.
#
# Resume is the default: re-running the same command reuses cached LLM calls,
# completed nodes, and releases dead-worker leases.  Use FRESH=1 to restart.
# Horizontal workers on one host: pass SHARDS="0" / "1" in separate shells.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
CONFIG="${CONFIG:-configs/browsecomp_strict_a100.yaml}"
RUN_DIR="${RUN_DIR:-runs/browsecomp-strict-10000}"
DATA_DIR="${DATA_DIR:-data/browsecomp}"
export PYTHONPATH="${PYTHONPATH:-src}"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

ARGS=(run --config "$CONFIG" --run-dir "$RUN_DIR" --data-dir "$DATA_DIR")
if [ -n "${SHARDS:-}" ]; then
  ARGS+=(--shards "$SHARDS")
fi
if [ -n "${MAX_ROOTS:-}" ]; then
  ARGS+=(--max-roots "$MAX_ROOTS")
fi
if [ "${FRESH:-0}" = "1" ]; then
  ARGS+=(--fresh)
fi

exec "$PY" -m mas_labeling "${ARGS[@]}" "$@"
