#!/usr/bin/env bash
# Serve one or more independent vLLM OpenAI-compatible replicas on one
# multi-GPU host (default target: 8 x A100 80GB).
#
# Required environment:
#   MODEL     model/checkpoint path (local dir or HF repo id)
#   TP_SIZE   tensor-parallel GPUs per replica (must divide NUM_GPUS)
#
# Replica count is derived automatically: REPLICAS = NUM_GPUS / TP_SIZE.
# Examples on an 8-GPU host:
#   MODEL=/path/to/checkpoint TP_SIZE=8 scripts/serve_vllm_pool.sh   # 1 replica, 8 GPUs
#   MODEL=/path/to/checkpoint TP_SIZE=4 scripts/serve_vllm_pool.sh   # 2 replicas, 4 GPUs each
#   MODEL=/path/to/checkpoint TP_SIZE=2 scripts/serve_vllm_pool.sh   # 4 replicas, 2 GPUs each
#   MODEL=/path/to/checkpoint TP_SIZE=1 scripts/serve_vllm_pool.sh   # 8 replicas, 1 GPU each
#
# Optional environment:
#   NUM_GPUS=8             total GPUs to use (default 8)
#   GPU_IDS=0,1,2,3        explicit physical GPU ids (overrides NUM_GPUS default)
#   REPLICAS=...           override the derived replica count (<= NUM_GPUS/TP_SIZE)
#   BASE_PORT=8000         replica i listens on BASE_PORT+i (127.0.0.1)
#   SERVED_MODEL_NAME      model id returned by /v1/models (default: MODEL)
#   MAX_MODEL_LEN=32768, GPU_MEMORY_UTILIZATION=0.92, MAX_NUM_SEQS=64
#   DTYPE=bfloat16, VLLM_API_KEY=EMPTY, ENABLE_PREFIX_CACHING=1
#   PIPELINE_PARALLEL_SIZE=1, EXTRA_ARGS="..."
#   LOG_DIR=logs/vllm, ENDPOINTS_FILE=$LOG_DIR/endpoints.txt
#   HEALTH_TIMEOUT=1800, HEALTH_INTERVAL=5
#
# Once all replicas answer GET /v1/models, the script prints:
#   VLLM_BASE_URLS=http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1,...
# and writes the same comma-separated list to ENDPOINTS_FILE.  Point the
# labeling config's llm.endpoints.<name>.base_urls at that list (directly or
# via VLLM_BASE_URLS).  The script then stays in the foreground and stops all
# replicas on exit/Ctrl-C.
set -euo pipefail

die() {
  echo "serve_vllm_pool.sh: error: $*" >&2
  exit 64
}

if [ -z "${MODEL:-}" ]; then
  die "MODEL is required (e.g. MODEL=/path/to/model TP_SIZE=2 scripts/serve_vllm_pool.sh)"
fi
if [ -z "${TP_SIZE:-}" ]; then
  die "TP_SIZE is required (tensor-parallel size per replica: 1, 2, 4, or 8)"
fi
case "$TP_SIZE" in
  ''|*[!0-9]*) die "TP_SIZE must be a positive integer (got '$TP_SIZE')" ;;
esac
[ "$TP_SIZE" -ge 1 ] || die "TP_SIZE must be >= 1"

# GPU inventory.  CUDA_VISIBLE_DEVICES is honored as the physical GPU id list.
if [ -z "${GPU_IDS:-}" ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  GPU_IDS="$CUDA_VISIBLE_DEVICES"
fi
if [ -n "${GPU_IDS:-}" ]; then
  GPU_LIST=$(printf '%s' "$GPU_IDS" | tr ',' ' ')
  GPU_COUNT=0
  for _gpu in $GPU_LIST; do GPU_COUNT=$((GPU_COUNT + 1)); done
  [ "$GPU_COUNT" -ge 1 ] || die "GPU_IDS is empty"
  NUM_GPUS="${NUM_GPUS:-$GPU_COUNT}"
else
  NUM_GPUS="${NUM_GPUS:-8}"
  case "$NUM_GPUS" in
    ''|*[!0-9]*) die "NUM_GPUS must be a positive integer (got '$NUM_GPUS')" ;;
  esac
  [ "$NUM_GPUS" -ge 1 ] || die "NUM_GPUS must be >= 1"
  GPU_LIST=$(seq 0 $((NUM_GPUS - 1)))
fi
case "$NUM_GPUS" in
  ''|*[!0-9]*) die "NUM_GPUS must be a positive integer (got '$NUM_GPUS')" ;;
esac
[ "$NUM_GPUS" -ge 1 ] || die "NUM_GPUS must be >= 1"

GPU_LIST_COUNT=0
for _gpu in $GPU_LIST; do GPU_LIST_COUNT=$((GPU_LIST_COUNT + 1)); done
if [ "$GPU_LIST_COUNT" -ne "$NUM_GPUS" ]; then
  die "GPU list has $GPU_LIST_COUNT entries but NUM_GPUS=$NUM_GPUS"
fi
if [ $((NUM_GPUS % TP_SIZE)) -ne 0 ]; then
  die "TP_SIZE=$TP_SIZE must divide NUM_GPUS=$NUM_GPUS"
fi
MAX_REPLICAS=$((NUM_GPUS / TP_SIZE))
REPLICAS="${REPLICAS:-$MAX_REPLICAS}"
case "$REPLICAS" in
  ''|*[!0-9]*) die "REPLICAS must be a positive integer (got '$REPLICAS')" ;;
esac
[ "$REPLICAS" -ge 1 ] || die "REPLICAS must be >= 1"
if [ "$REPLICAS" -gt "$MAX_REPLICAS" ]; then
  die "REPLICAS=$REPLICAS needs $((REPLICAS * TP_SIZE)) GPUs, exceeds NUM_GPUS=$NUM_GPUS (TP_SIZE=$TP_SIZE)"
fi

if ! command -v vllm >/dev/null 2>&1; then
  echo "vllm CLI not found. Install on the GPU host with: pip install 'vllm>=0.6'" >&2
  exit 127
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required for the replica health check" >&2
  exit 127
fi

HOST="${HOST:-127.0.0.1}"
BASE_PORT="${BASE_PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$MODEL}"
PIPELINE_PARALLEL_SIZE="${PIPELINE_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
DTYPE="${DTYPE:-bfloat16}"
VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
LOG_DIR="${LOG_DIR:-logs/vllm}"
ENDPOINTS_FILE="${ENDPOINTS_FILE:-$LOG_DIR/endpoints.txt}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-1800}"
HEALTH_INTERVAL="${HEALTH_INTERVAL:-5}"

mkdir -p "$LOG_DIR"
mkdir -p "$(dirname "$ENDPOINTS_FILE")"

# Bash 3.2-compatible indexed array of physical GPU ids.
GPU_ARR=()
for _gpu in $GPU_LIST; do GPU_ARR+=("$_gpu"); done

ARGS_BASE=(
  --model "$MODEL"
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST"
  --tensor-parallel-size "$TP_SIZE"
  --pipeline-parallel-size "$PIPELINE_PARALLEL_SIZE"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-num-seqs "$MAX_NUM_SEQS"
  --api-key "$VLLM_API_KEY"
)
if [ "$ENABLE_PREFIX_CACHING" = "1" ]; then
  ARGS_BASE+=(--enable-prefix-caching)
fi

PIDS=""
PORTS=""
LOGS=""
cleanup() {
  trap - EXIT INT TERM
  if [ -n "$PIDS" ]; then
    for pid in $PIDS; do
      if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
      fi
    done
    for pid in $PIDS; do
      wait "$pid" 2>/dev/null || true
    done
  fi
  PIDS=""
}
on_signal() {
  cleanup
  exit 0
}
trap cleanup EXIT
trap on_signal INT TERM

for i in $(seq 0 $((REPLICAS - 1))); do
  gpus=""
  for j in $(seq 0 $((TP_SIZE - 1))); do
    idx=$((i * TP_SIZE + j))
    g="${GPU_ARR[$idx]}"
    if [ -z "$gpus" ]; then
      gpus="$g"
    else
      gpus="$gpus,$g"
    fi
  done
  port=$((BASE_PORT + i))
  log="$LOG_DIR/vllm_replica_${i}_port${port}.log"
  echo "[serve_vllm_pool] launching replica $i/$REPLICAS: GPUs=$gpus port=$port log=$log" >&2
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$gpus" vllm serve "${ARGS_BASE[@]}" --port "$port" $EXTRA_ARGS \
    >"$log" 2>&1 &
  pid=$!
  PIDS="$PIDS $pid"
  PORTS="$PORTS $port"
  LOGS="$LOGS $log"
done

show_logs() {
  echo "---- vLLM replica logs (tail) ----" >&2
  for log in $LOGS; do
    echo "==> $log <==" >&2
    tail -n 25 "$log" >&2 || true
  done
}

deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
echo "[serve_vllm_pool] waiting up to ${HEALTH_TIMEOUT}s for $REPLICAS replica(s) to pass /v1/models ..." >&2
while true; do
  for pid in $PIDS; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[serve_vllm_pool] error: a vLLM replica exited before becoming ready" >&2
      show_logs
      exit 1
    fi
  done
  all_ready=1
  for port in $PORTS; do
    if ! curl -fsS --max-time 5 \
      -H "Authorization: Bearer $VLLM_API_KEY" \
      "http://$HOST:$port/v1/models" >/dev/null 2>&1; then
      all_ready=0
      break
    fi
  done
  if [ "$all_ready" -eq 1 ]; then
    break
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "[serve_vllm_pool] error: timed out after ${HEALTH_TIMEOUT}s waiting for replicas" >&2
    show_logs
    exit 1
  fi
  sleep "$HEALTH_INTERVAL"
done

ENDPOINTS=""
for port in $PORTS; do
  url="http://$HOST:$port/v1"
  if [ -z "$ENDPOINTS" ]; then
    ENDPOINTS="$url"
  else
    ENDPOINTS="$ENDPOINTS,$url"
  fi
done
printf '%s\n' "$ENDPOINTS" > "$ENDPOINTS_FILE"
echo "[serve_vllm_pool] all $REPLICAS replica(s) ready: model=$SERVED_MODEL_NAME TP_SIZE=$TP_SIZE NUM_GPUS=$NUM_GPUS"
echo "VLLM_BASE_URLS=$ENDPOINTS"
echo "ENDPOINTS_FILE=$ENDPOINTS_FILE"
echo "Export for labeling: export VLLM_BASE_URLS=\"$ENDPOINTS\""

# Keep the replicas alive; fail fast if one dies.  cleanup() kills the rest.
while true; do
  for pid in $PIDS; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[serve_vllm_pool] error: a vLLM replica exited; stopping pool" >&2
      show_logs
      exit 1
    fi
  done
  sleep "$HEALTH_INTERVAL"
done
