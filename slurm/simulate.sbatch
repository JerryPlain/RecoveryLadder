#!/bin/bash
# One of the scripts that play episodes (evaluate.py, hand_over.py --to policy|restart, replay.py), on one GPU:
#   sbatch slurm/simulate.sbatch scripts/evaluate.py --setting askew --split val --tasks 0 --tag t0_policy
#SBATCH --job-name=ladder
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV
cd "$SLURM_SUBMIT_DIR"
source setup/env.sh
"$LIBERO_PYTHON" "$@"
