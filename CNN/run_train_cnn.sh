#!/bin/bash
#SBATCH --job-name=train-cnn
#SBATCH --partition=hima
#SBATCH --constraint=hi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=cnn_%j.out
#SBATCH --error=cnn_%j.err

set -e

cd ~/ucla_mri
source ~/envs/nndl_env/bin/activate

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

echo "Starting CNN training: $(date)"
echo "Running on: $(hostname)"

python -u train_cnn.py

echo "CNN training finished: $(date)"
