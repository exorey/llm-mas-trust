#!/usr/bin/env bash
# Full deterministic mock acceptance suite:
#   smoke -> projections -> 321-root load (>=10k pairs) -> SFT -> 35-cell eval
#   -> kill/resume equivalence -> reports/acceptance/{acceptance_summary.json,acceptance_report.md}
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
export PYTHONPATH="${PYTHONPATH:-src}"
exec "$PY" scripts/mock_acceptance.py "$@"
