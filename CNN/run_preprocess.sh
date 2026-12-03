#!/bin/bash
#SBATCH --job-name=t1-preprocess
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-23:00:00
#SBATCH --output=preprocess-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source ~/envs/nndl_env/bin/activate
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
echo "Starting preprocessing: $(date)"
echo "Node: $(hostname)"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python -u "${script_dir}/../preprocess_t1.py" data/ds000030 processed --exclude-ghosting
echo "Finished: $(date)"
