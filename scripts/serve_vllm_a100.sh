#!/usr/bin/env bash
# Serve the 70B-class base model (or an SFT checkpoint merged to full weights)
# with vLLM's OpenAI-compatible API on NVIDIA A100 80GB.
#
# Defaults target 2 x A100 80GB (TP=2, bf16) for Qwen2.5-72B-Instruct.
# For 1 x A100 80GB use an AWQ checkpoint, e.g.:
#   MODEL=Qwen/Qwen2.5-72B-Instruct-AWQ TENSOR_PARALLEL_SIZE=1 \
#     GPU_MEMORY_UTILIZATION=0.90 DTYPE=float16 scripts/serve_vllm_a100.sh
#
# Prefix caching is enabled so the shared task prompt + growing dialogue +
# K solver samples hit the KV cache.  The labeling client also talks to any
# hosted OpenAI-compatible endpoint (set base_url/api_key_env in the config).
#
# Serving several checkpoints (base, sft-orchestrator, sft-subagent, joint):
# run one server per checkpoint on different ports (8002, 8003, ...) and point
# each method/role base_url at it, or pass --served-model-name aliases with
# --enable-lora --lora-modules name=/path/to/adapter (uncomment below).
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-72B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$MODEL}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
PIPELINE_PARALLEL_SIZE="${PIPELINE_PARALLEL_SIZE:-1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
DTYPE="${DTYPE:-bfloat16}"
VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

if ! command -v vllm >/dev/null 2>&1; then
  echo "vllm CLI not found. Install on the A100 host with: pip install 'vllm>=0.6'" >&2
  exit 127
fi

ARGS=(
  --model "$MODEL"
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST"
  --port "$PORT"
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
  --pipeline-parallel-size "$PIPELINE_PARALLEL_SIZE"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-num-seqs "$MAX_NUM_SEQS"
  --api-key "$VLLM_API_KEY"
)
if [ "$ENABLE_PREFIX_CACHING" = "1" ]; then
  ARGS+=(--enable-prefix-caching)
fi
# Optional LoRA adapters (uncomment to serve adapters on one base server):
# ARGS+=(--enable-lora --max-lora-rank 64 \
#   --lora-modules sft-orchestrator=/models/sft/orchestrator \
#                  sft-subagent=/models/sft/subagent \
#                  sft-joint-no-ig=/models/sft/joint_no_ig \
#                  sft-joint-ig=/models/sft/joint_ig)

echo "Launching vLLM: vllm serve ${ARGS[*]} ${EXTRA_ARGS}" >&2
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
  export CUDA_VISIBLE_DEVICES
fi
# shellcheck disable=SC2086
exec vllm serve "${ARGS[@]}" $EXTRA_ARGS
