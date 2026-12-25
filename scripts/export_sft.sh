#!/usr/bin/env bash
# Build + validate streaming orchestrator/subagent SFT role examples from a
# finished labeling run.
#
#   RUN_DIR=runs/browsecomp-strict-10000 scripts/export_sft.sh
#   RUN_DIR=... OUT_DIR=... SHARDS=4 scripts/export_sft.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
RUN_DIR="${RUN_DIR:-runs/browsecomp-strict-10000}"
EXPORT_DIR="${EXPORT_DIR:-${RUN_DIR}/export}"
OUT_DIR="${OUT_DIR:-${RUN_DIR}/sft}"
SHARDS="${SHARDS:-1}"
export PYTHONPATH="${PYTHONPATH:-src}"

exec "$PY" -m mas_labeling sft \
  --export-dir "$EXPORT_DIR" \
  --out-dir "$OUT_DIR" \
  --shards "$SHARDS" \
  --validate "$@"
