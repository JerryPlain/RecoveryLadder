#!/bin/bash
# One of the scripts of the models (encode.py, train_world_model.py, check_models.py), on one GPU:
#   sbatch slurm/models.sbatch scripts/train_world_model.py --features runs/askew/inputs/<run> --out checkpoints/t0
# or the five members of the value side by side on one GPU, with MEMBERS=1 in front:
#   MEMBERS=1 sbatch --export=MEMBERS slurm/models.sbatch scripts/train_value.py --features runs/askew/inputs/<run> --out checkpoints/t0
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
if [ -n "${MEMBERS:-}" ]; then
    for member in 0 1 2 3 4; do "$MODELS_PYTHON" "$@" --member "$member" & done
    wait
else
    "$MODELS_PYTHON" "$@"
fi
