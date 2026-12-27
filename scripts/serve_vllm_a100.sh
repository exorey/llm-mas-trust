#!/usr/bin/env bash
# Backwards-compatible single-replica wrapper around serve_vllm_pool.sh.
#
# Usage (MODEL is required; TP defaults to 2, port 8000, one server):
#   MODEL=/path/to/checkpoint scripts/serve_vllm_a100.sh
# Environment overrides still work: MODEL, TENSOR_PARALLEL_SIZE (or TP_SIZE),
# PORT (or BASE_PORT), SERVED_MODEL_NAME, MAX_MODEL_LEN, GPU_MEMORY_UTILIZATION,
# MAX_NUM_SEQS, DTYPE, VLLM_API_KEY, ENABLE_PREFIX_CACHING, EXTRA_ARGS,
# CUDA_VISIBLE_DEVICES.
#
# For multiple replicas on an 8xA100 host, call the pool script directly:
#   MODEL=/path/to/model TP_SIZE=2 scripts/serve_vllm_pool.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

MODEL="${MODEL:-}"
if [ -z "$MODEL" ]; then
  echo "serve_vllm_a100.sh: error: MODEL is required" >&2
  exit 64
fi
TP_SIZE="${TP_SIZE:-${TENSOR_PARALLEL_SIZE:-2}}"
BASE_PORT="${BASE_PORT:-${PORT:-8000}}"

# Map the old single-server GPU visibility to an explicit GPU id list (first
# TP_SIZE visible GPUs for the single replica).
if [ -z "${GPU_IDS:-}" ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  GPU_IDS=$(printf '%s' "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | head -n "$TP_SIZE" | paste -sd, -)
  unset CUDA_VISIBLE_DEVICES
fi
NUM_GPUS="${NUM_GPUS:-$TP_SIZE}"
REPLICAS="${REPLICAS:-1}"

export MODEL TP_SIZE BASE_PORT NUM_GPUS REPLICAS
if [ -n "${GPU_IDS:-}" ]; then
  export GPU_IDS
fi

exec "$SCRIPT_DIR/serve_vllm_pool.sh" "$@"
