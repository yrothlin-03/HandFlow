#!/bin/bash
# GIFs (real | generated) and motion statistics of a 198D HandMDM model (handmdm_visualize198.py).
# CPU only. Submit from ~/HandFlow (arguments go to handmdm_visualize198.py):
#   sbatch jobs/handmdm_visualize198.sbatch checkpoints/handmdm198d/c2/metrics/handx/val/guidance10.0_epoch299/motions_seed1234.npz
#SBATCH -p CPU
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=handmdm_visualize198
#SBATCH --output=/home/infres/tpalagi-24/HandFlow/logs/handmdm_eval/%x_%j.out
#SBATCH --error=/home/infres/tpalagi-24/HandFlow/logs/handmdm_eval/%x_%j.err

set -euo pipefail

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

module load python/3.10.12
source ~/.venvs/handflow/bin/activate

cd /home/infres/tpalagi-24/HandFlow

echo "date: $(date) | node: $(hostname)"
echo "commit: $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted change(s)"
echo "args: $*"

python handmdm_visualize198.py "$@"
