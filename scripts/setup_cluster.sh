#!/usr/bin/env bash
# One-time cluster setup: create .venv, install dependencies, cache the model.
#
# Run on a login node or any host with Python and access to Hugging Face.
# The model cache path is HF_HOME (put it on shared storage so GPU nodes see it).
#
# Environment:
#   PYTHON      Python used to create the venv (default: python3)
#   VENV_DIR    venv directory (default: .venv)
#   MODEL_ID    model to download (default: mistralai/mistral-small-3.2-24b-instruct)
#   HF_HOME     Hugging Face cache directory (default: ~/.cache/huggingface)
#   HF_TOKEN    optional Hugging Face token for gated repositories
set -euo pipefail

usage() {
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
MODEL_ID="${MODEL_ID:-mistralai/mistral-small-3.2-24b-instruct}"
export MODEL_ID
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "setup_cluster.sh: error: Python not found: $PYTHON" >&2
  exit 127
fi

VENV_PY="${VENV_DIR}/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "[setup_cluster] creating venv in ${VENV_DIR} with ${PYTHON}"
  "$PYTHON" -m venv "$VENV_DIR"
else
  echo "[setup_cluster] reusing venv in ${VENV_DIR}"
fi
if [ ! -x "$VENV_PY" ]; then
  echo "setup_cluster.sh: error: venv python not found at ${VENV_PY}" >&2
  exit 1
fi

echo "[setup_cluster] installing Python dependencies"
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install -r requirements.txt
"$VENV_PY" -m pip install 'vllm>=0.6'

echo "[setup_cluster] downloading ${MODEL_ID} into HF_HOME=${HF_HOME}"
mkdir -p "$HF_HOME"
"$VENV_PY" - <<'PY'
import os
from huggingface_hub import snapshot_download

model_id = os.environ["MODEL_ID"]
path = snapshot_download(repo_id=model_id)
print(f"[setup_cluster] model cached at {path}")
PY

echo "[setup_cluster] setup complete"
echo "Use the same HF_HOME and venv when running:"
echo "  export HF_HOME=\"${HF_HOME}\""
echo "  scripts/run_cluster.sh configs/browsecomp_strict.yaml"

missing=""
for path in \
  data/browsecomp/roots.jsonl \
  data/browsecomp/gold.jsonl \
  data/browsecomp/corpus.sqlite3 \
  data/browsecomp/qrels/qrel_golds.txt \
  data/browsecomp/qrels/qrel_evidence.txt
do
  [ -f "$path" ] || missing="${missing} ${path}"
done
if [ -n "$missing" ]; then
  echo "Note: selection data/qrels still missing:${missing}" >&2
  echo "Put them under data/browsecomp/ before the real run." >&2
fi
