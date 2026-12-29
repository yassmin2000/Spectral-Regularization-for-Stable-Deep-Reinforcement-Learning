#!/usr/bin/env bash
# Train one configuration. Run from the repository root.
#
#   bash scripts/run_experiment.sh <method> <env> <update_ratio> [extra flags]
#
#   method        baseline | resets | spectral
#   env           walker-walk | cheetah-run | quadruped-run | humanoid-run
#   update_ratio  16 | 32 | 64
#
# Extra flags go to src/train_parallel.py and override the values below.
set -euo pipefail

if [ "$#" -lt 3 ]; then
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi

method=$1; env_name=$2; ratio=$3; shift 3

case "$method" in
  baseline) flags=(--network_regularization=1 --plasticity_regularization=0) ;;
  resets)   flags=(--network_regularization=1 --plasticity_regularization=1) ;;
  spectral) flags=(--network_regularization=5 --plasticity_regularization=0
                   --actor_network=1 --reg_strength=0.0001) ;;
  *) echo "Unknown method: $method (use baseline, resets or spectral)" >&2; exit 1 ;;
esac

python src/train_parallel.py \
  --env_name="$env_name" \
  --updates_per_step="$ratio" \
  --critic_regularization=0 \
  --hidden_dims=256,256 \
  --num_seeds=10 \
  --max_steps=560000 \
  --suffix="_$method" \
  "${flags[@]}" "$@"
