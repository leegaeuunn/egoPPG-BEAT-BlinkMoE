#!/usr/bin/env bash
# Train every (config, seed, fold) sequentially on one GPU. Completed folds are
# skipped automatically (metrics.json exists), so the script can be re-run.
#
#   GPU=0 SEEDS="0 1 2" CONFIGS="beat_reference blinkbeat blinkbeat_shuffled" bash scripts/run_sweep.sh
#
# To use several GPUs, start one process per GPU with disjoint CONFIGS or SEEDS.
set -euo pipefail

cd "$(dirname "$0")/.."
GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1 2}"
FOLDS="${FOLDS:-0 1 2 3 4}"
CONFIGS="${CONFIGS:-beat_reference blinkbeat blinkbeat_shuffled}"

for config in $CONFIGS; do
  for seed in $SEEDS; do
    for fold in $FOLDS; do
      echo "=== ${config} seed=${seed} fold=${fold} (GPU ${GPU}) ==="
      # Config file names equal their experiment.output_name.
      run_dir="${BLINKBEAT_OUTPUT_ROOT:-outputs}/${config}/seed_${seed}/fold_${fold}"
      extra=()
      if [[ -f "${run_dir}/last_checkpoint.pt" && ! -f "${run_dir}/metrics.json" ]]; then
        extra=(--resume)
      fi
      CUDA_VISIBLE_DEVICES="$GPU" python scripts/train.py \
        --config "configs/${config}.yaml" --seed "$seed" --fold "$fold" --device cuda:0 ${extra[@]+"${extra[@]}"}
    done
  done
done
