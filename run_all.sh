#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
GPU_LABEL=${GPU_LABEL:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')}
for dataset in wt2 c4 sumo; do
  for method in 2 3 dynamic; do
    extra=()
    if [[ $dataset == sumo ]]; then
      extra=(--sumo-dir "${SUMO_DIR:-data/sumo}" --sumo-validator "${SUMO_VALIDATOR:?Set SUMO_VALIDATOR to a trusted evaluator executable}")
    fi
    python run.py --dataset "$dataset" --method "$method" --out "results/$GPU_LABEL/1b/$dataset/$method" "${extra[@]}" "$@"
  done
done
for dataset in wt2 c4; do
  for method in 2 3 dynamic; do
    python run.py --model meta-llama/Llama-2-7b-hf --dataset "$dataset" --method "$method" --out "results/$GPU_LABEL/7b/$dataset/$method" "$@"
  done
done
