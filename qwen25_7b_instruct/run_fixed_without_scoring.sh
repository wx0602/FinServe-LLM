#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export PYTHONPATH="$PWD:$PWD/inference_optimizations"
trap 'echo "$?" > logs/formal_fixed.exit' EXIT
while [[ ! -s inference_optimizations/outputs/pilot/judge_exchange/requests.json ]]; do
  if ! pgrep -f '^bash \./run_formal_initial\.sh$' >/dev/null; then
    echo "The training and validation inference job stopped before exporting the validation panel." >&2
    exit 1
  fi
  sleep 30
done
../.venv/bin/python -u run_inference.py formal-fixed
