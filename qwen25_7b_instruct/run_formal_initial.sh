#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export PYTHONPATH="$PWD:$PWD/inference_optimizations"
exp_python=../.venv/bin/python
"$exp_python" -u select_gpu.py
"$exp_python" -u run_training.py both
"$exp_python" -u run_inference.py pilot
"$exp_python" -u judge_exchange.py prepare pilot
