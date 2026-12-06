#!/bin/bash
#SBATCH --job-name=t1-autoencoder
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=pretrain-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
# Submit from the project root with your CUDA-enabled Python environment active.
python -u pretrain.py --data "${DATA_DIR:-data/preprocessed/v1/aomic}" \
    --output "${RUN_DIR:-runs/aomic-ae}" "$@"
