#!/usr/bin/env bash
# Run (or resume) strict dialog-trace labeling against the vLLM OpenAI server(s).
#
# Prerequisites:
#   1. scripts/serve_vllm_one.sh (or scripts/serve_vllm_pool.sh) is serving all
#      replicas and VLLM_BASE_URLS matches the config.
#   2. data/browsecomp/{roots,gold}.jsonl + corpus.sqlite3 are prepared.
#   3. `mas_labeling check-endpoints --config ... [--deploy ...]` passes and
#      `mas_labeling project --config ... --data-dir data/browsecomp` PASSes.
#
# Environment:
#   CONFIG   scientific config (default configs/browsecomp_strict.yaml)
#   DEPLOY   optional deploy overlay (e.g. configs/deploy/8gpu.yaml,
#            configs/deploy/routerai.yaml)
#   RUN_DIR, DATA_DIR, SHARDS, MAX_ROOTS, FRESH=1, MODEL_ID, VLLM_BASE_URLS
#   VLLM_API_KEY (defaults to EMPTY for local vLLM)
# Values passed in the environment override values from .env.
#
# Resume is the default.  Changing runtime settings (endpoints, workers,
# concurrency, rate limits, timeouts, retries, operational caps,
# storage.busy_timeout, paths) is allowed and logged as a
# `runtime_config_changed` event; changing scientific settings (sampling,
# dedup, model identity/decoding/prices, tool semantics, split, cascade) or
# `run.shard_count` is refused.  Use FRESH=1 to start over.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -f .env ]; then
  # Load .env as defaults: variables already set in the environment win.
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line#"${line%%[![:space:]]*}"}"
    case "$line" in ''|'#'*) continue ;; esac
    case "$line" in export\ *) line="${line#export }" ;; esac
    key="${line%%=*}"
    val="${line#*=}"
    case "$key" in ''|*[!A-Za-z0-9_]*) continue ;; esac
    if ! printenv "$key" >/dev/null 2>&1; then
      export "$key=$val"
    fi
  done < .env
fi

PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi
CONFIG="${CONFIG:-configs/browsecomp_strict.yaml}"
DEPLOY="${DEPLOY:-}"
RUN_DIR="${RUN_DIR:-runs/browsecomp-strict-10000}"
DATA_DIR="${DATA_DIR:-data/browsecomp}"
export PYTHONPATH="${PYTHONPATH:-src}"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

ARGS=(run --config "$CONFIG" --run-dir "$RUN_DIR" --data-dir "$DATA_DIR")
if [ -n "$DEPLOY" ]; then
  ARGS+=(--deploy "$DEPLOY")
fi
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
