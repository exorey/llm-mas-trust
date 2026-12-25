#!/usr/bin/env bash
# Joint orchestrator+subagent SFT on A100.
#
# Default: 1 x A100 80GB, 70B QLoRA (4-bit NF4 + LoRA r=64), bf16 compute,
# FlashAttention-2, gradient checkpointing, assistant-only loss.
#
# 2 x A100 80GB LoRA with DeepSpeed ZeRO-3:
#   LAUNCH=accelerate METHOD=lora OUTPUT_DIR=runs/sft/joint-lora scripts/train_sft_a100.sh
# 2 x A100 80GB full fine-tune with ZeRO-3:
#   LAUNCH=accelerate METHOD=full OUTPUT_DIR=runs/sft/joint-full scripts/train_sft_a100.sh
# Merge the adapter after LoRA training (for plain vLLM serving):
#   EXTRA_ARGS="--merge-adapter" scripts/train_sft_a100.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
SFT_DIR="${SFT_DIR:-runs/browsecomp-strict-10000/sft}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/sft/joint-qlora}"
MODEL="${MODEL:-Qwen/Qwen2.5-72B-Instruct}"
METHOD="${METHOD:-qlora}"
LAUNCH="${LAUNCH:-single}"
ATTN_IMPL="${ATTN_IMPL:-flash_attention_2}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EPOCHS="${EPOCHS:-2}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LR="${LR:-}"

ARGS=(
  --data-dir "$SFT_DIR"
  --model "$MODEL"
  --output-dir "$OUTPUT_DIR"
  --method "$METHOD"
  --attn-implementation "$ATTN_IMPL"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --grad-accum "$GRAD_ACCUM"
)
if [ -n "$LR" ]; then
  ARGS+=(--learning-rate "$LR")
fi

echo "Joint SFT: launch=${LAUNCH} method=${METHOD} model=${MODEL} sft=${SFT_DIR} -> ${OUTPUT_DIR}" >&2
if [ "$LAUNCH" = "accelerate" ]; then
  ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-scripts/accelerate_2xa100_zero3.yaml}"
  # shellcheck disable=SC2086
  exec accelerate launch --config_file "$ACCELERATE_CONFIG" scripts/train_sft.py "${ARGS[@]}" $EXTRA_ARGS
else
  # shellcheck disable=SC2086
  exec "$PY" scripts/train_sft.py "${ARGS[@]}" $EXTRA_ARGS
fi
