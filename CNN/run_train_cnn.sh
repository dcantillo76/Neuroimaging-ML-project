#!/bin/bash
#SBATCH --job-name=cnn-classifier
#SBATCH --partition=hima
#SBATCH --constraint=hi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=classifier_%j.out
#SBATCH --error=classifier_%j.err

set -e

cd ~/Neuroimaging-ML-project/CNN

module load cuda/12.3
source ~/envs/nndl_env/bin/activate

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

echo "Starting encoder-based CNN classifier: $(date)"
echo "Running on: $(hostname)"

python -u train_cnn.py

echo "CNN classifier finished: $(date)"
