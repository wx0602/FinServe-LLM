#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export PYTHONPATH="$PWD:$PWD/inference_optimizations"
trap 'echo "$?" > logs/no_scoring.exit' EXIT
exp_python=../.venv/bin/python
"$exp_python" -u select_gpu.py
"$exp_python" -u verify_llama.py templates
"$exp_python" -u inference_optimizations/plan.py audit
if [[ ! -s model_data_manifest.json ]]; then "$exp_python" -u freeze_inputs.py; fi
if [[ ! -s configs/local_smoke_pass.json ]]; then
  "$exp_python" -u run_training.py both --smoke
  "$exp_python" -u run_inference.py smoke
  "$exp_python" -u verify_llama.py outputs
fi
"$exp_python" -u run_training.py both
"$exp_python" -u run_inference.py pilot
"$exp_python" -u run_inference.py formal-fixed
