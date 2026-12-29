#!/usr/bin/env bash
# Launch one labeling config on a GPU node or inside a GPU job.
#
# Starts a local vLLM pool, waits for it, runs preflight checks, then runs the
# selection pipeline and stops the pool on exit.  Run scripts/setup_cluster.sh
# first and run this script only where GPUs are allocated.
#
# Usage:
#   scripts/run_cluster.sh [CONFIG]
#
# Environment:
#   CONFIG          config path when no positional argument is given
#   DEPLOY          deploy overlay (default: configs/deploy/8gpu.yaml)
#   DATA_DIR        prepared dataset directory (default: data/browsecomp)
#   RUN_DIR         run directory (default: runs/browsecomp-strict-10000)
#   MODEL_ID        served model id (default: mistralai/mistral-small-3.2-24b-instruct)
#   MODEL           model path or repo id passed to vLLM (default: MODEL_ID)
#   HF_HOME         model cache directory (use the same value as setup_cluster.sh)
#   TP_SIZE         tensor-parallel size per replica (default: 2)
#   NUM_GPUS        GPU count for serve_vllm_pool.sh (default: auto)
#   MAX_MODEL_LEN   vLLM context limit (default from serve_vllm_pool.sh: 32768)
#   VLLM_API_KEY    local vLLM key (default: EMPTY)
#   MAX_ROOTS, FRESH, SHARDS  passed through to the labeling run
#   POOL_READY_TIMEOUT  extra wait for the pool in seconds (default: HEALTH_TIMEOUT + 600)
set -euo pipefail

usage() {
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
}

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
esac
if [ "$#" -gt 1 ]; then
  echo "run_cluster.sh: error: expected at most one config path" >&2
  usage >&2
  exit 64
fi

cd "$(dirname "$0")/.."

RAW_CONFIG="${1:-}"
CONFIG="${RAW_CONFIG:-${CONFIG:-configs/browsecomp_strict.yaml}}"
DEPLOY="${DEPLOY:-configs/deploy/8gpu.yaml}"
DATA_DIR="${DATA_DIR:-data/browsecomp}"
RUN_DIR="${RUN_DIR:-runs/browsecomp-strict-10000}"

DEFAULT_MODEL="mistralai/mistral-small-3.2-24b-instruct"
MODEL_ID="${MODEL_ID:-$DEFAULT_MODEL}"
MODEL="${MODEL:-$MODEL_ID}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$MODEL_ID}"
VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"
TP_SIZE="${TP_SIZE:-2}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-1800}"
POOL_READY_TIMEOUT="${POOL_READY_TIMEOUT:-$((HEALTH_TIMEOUT + 600))}"

export MODEL MODEL_ID SERVED_MODEL_NAME VLLM_API_KEY TP_SIZE HEALTH_TIMEOUT

VENV_DIR="${VENV_DIR:-.venv}"
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
else
  PY="${VENV_DIR}/bin/python"
fi
if ! command -v "$PY" >/dev/null 2>&1 && [ ! -x "$PY" ]; then
  echo "run_cluster.sh: error: Python not found (${PY}); run scripts/setup_cluster.sh first" >&2
  exit 127
fi
if command -v "$PY" >/dev/null 2>&1; then
  PY="$(command -v "$PY")"
fi
PY_DIR="$(cd "$(dirname "$PY")" && pwd)"
PY="${PY_DIR}/$(basename "$PY")"
export PATH="${PY_DIR}:${PATH}"

if ! command -v vllm >/dev/null 2>&1; then
  echo "run_cluster.sh: error: vllm not found in ${PY_DIR}; run scripts/setup_cluster.sh first" >&2
  exit 127
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "run_cluster.sh: error: curl is required for vLLM health checks" >&2
  exit 127
fi
if [ ! -f "$CONFIG" ]; then
  echo "run_cluster.sh: error: config not found: $CONFIG" >&2
  exit 1
fi
if [ -n "$DEPLOY" ] && [ ! -f "$DEPLOY" ]; then
  echo "run_cluster.sh: error: deploy overlay not found: $DEPLOY" >&2
  exit 1
fi

export PYTHONPATH="${PYTHONPATH:-src}"

echo "[run_cluster] config=${CONFIG} deploy=${DEPLOY:-none} model=${MODEL_ID}"
echo "[run_cluster] data_dir=${DATA_DIR} run_dir=${RUN_DIR}"

echo "[run_cluster] checking config, data and qrels"
"$PY" - "$CONFIG" "$DEPLOY" "$DATA_DIR" <<'PY'
import sys
from pathlib import Path

from mas_labeling.config import load_config

config_path, deploy_path, data_dir = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = load_config(config_path, deploy=deploy_path or None)

required = []
if cfg.data.roots_path:
    required.append(Path(cfg.data.roots_path))
if cfg.data.gold_path:
    required.append(Path(cfg.data.gold_path))
if cfg.tools.kind == "sqlite" and cfg.tools.db_path:
    required.append(Path(cfg.tools.db_path))
if cfg.data.qrels_dir:
    qrels = Path(cfg.data.qrels_dir)
    required.extend([qrels / "qrel_golds.txt", qrels / "qrel_evidence.txt"])
prepared = Path(data_dir)
required.extend(
    [
        prepared / "roots.jsonl",
        prepared / "gold.jsonl",
        prepared / "split_manifest.json",
    ]
)
missing = sorted({str(path) for path in required if not path.is_file()})
if missing:
    print("run_cluster.sh: missing required file(s):", file=sys.stderr)
    for item in missing:
        print(f"  {item}", file=sys.stderr)
    raise SystemExit(1)
PY

if [ -z "${NUM_GPUS:-}" ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    detected="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
    if [ "${detected:-0}" -gt 0 ]; then
      NUM_GPUS="$detected"
    fi
  fi
fi
if [ -n "${NUM_GPUS:-}" ]; then
  export NUM_GPUS
fi
HEALTH_INTERVAL="${HEALTH_INTERVAL:-5}"
export HEALTH_INTERVAL
echo "[run_cluster] vllm: TP_SIZE=${TP_SIZE} gpus=${NUM_GPUS:-auto} model=${MODEL}"

LOG_DIR="${LOG_DIR:-logs/vllm}"
ENDPOINTS_FILE="${ENDPOINTS_FILE:-$LOG_DIR/endpoints.txt}"
POOL_LOG="${POOL_LOG:-$LOG_DIR/pool.out}"
export LOG_DIR ENDPOINTS_FILE
mkdir -p "$LOG_DIR"
rm -f "$ENDPOINTS_FILE"
: > "$POOL_LOG"

POOL_PID=""
cleanup() {
  status=$?
  trap - EXIT INT TERM
  if [ -n "${POOL_PID:-}" ] && kill -0 "$POOL_PID" 2>/dev/null; then
    kill "$POOL_PID" 2>/dev/null || true
    wait "$POOL_PID" 2>/dev/null || true
  fi
  return "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[run_cluster] starting vLLM pool (log: ${POOL_LOG})"
bash scripts/serve_vllm_pool.sh > "$POOL_LOG" 2>&1 &
POOL_PID=$!

deadline=$(( $(date +%s) + POOL_READY_TIMEOUT ))
while [ ! -s "$ENDPOINTS_FILE" ]; do
  if ! kill -0 "$POOL_PID" 2>/dev/null; then
    wait "$POOL_PID" 2>/dev/null || true
    echo "run_cluster.sh: error: vLLM pool exited before becoming ready" >&2
    tail -n 80 "$POOL_LOG" >&2 || true
    exit 1
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "run_cluster.sh: error: timed out after ${POOL_READY_TIMEOUT}s waiting for vLLM" >&2
    tail -n 80 "$POOL_LOG" >&2 || true
    exit 1
  fi
  sleep 2
done

VLLM_BASE_URLS="$(cat "$ENDPOINTS_FILE")"
export VLLM_BASE_URLS
echo "[run_cluster] vLLM ready: ${VLLM_BASE_URLS}"

MC_ARGS=(--config "$CONFIG")
if [ -n "$DEPLOY" ]; then
  MC_ARGS+=(--deploy "$DEPLOY")
fi

echo "[run_cluster] preflight: check-endpoints"
"$PY" -m mas_labeling check-endpoints "${MC_ARGS[@]}"

echo "[run_cluster] preflight: project"
"$PY" -m mas_labeling project "${MC_ARGS[@]}" --data-dir "$DATA_DIR"

echo "[run_cluster] running selection pipeline"
RUN_ARGS=(run --config "$CONFIG" --run-dir "$RUN_DIR" --data-dir "$DATA_DIR")
if [ -n "$DEPLOY" ]; then
  RUN_ARGS+=(--deploy "$DEPLOY")
fi
if [ -n "${SHARDS:-}" ]; then
  RUN_ARGS+=(--shards "$SHARDS")
fi
if [ -n "${MAX_ROOTS:-}" ]; then
  RUN_ARGS+=(--max-roots "$MAX_ROOTS")
fi
if [ "${FRESH:-0}" = "1" ]; then
  RUN_ARGS+=(--fresh)
fi
"$PY" -m mas_labeling "${RUN_ARGS[@]}"

echo "[run_cluster] done: ${RUN_DIR}/report.json and ${RUN_DIR}/report.md"
echo "[run_cluster] SFT role examples: RUN_DIR=${RUN_DIR} scripts/export_sft.sh"
