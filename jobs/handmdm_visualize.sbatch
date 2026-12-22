#!/bin/bash
# GIFs of the official HandMDM: real | paper | corrected noise (handmdm_visualize.py).
# CPU only, after jobs/handmdm_eval.sbatch --noise variance std. Submit from ~/HandFlow:
#   sbatch jobs/handmdm_visualize.sbatch --split test_seen
#SBATCH -p CPU
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=handmdm_visualize
#SBATCH --output=/home/infres/tpalagi-24/HandFlow/logs/handmdm_eval/%x_%j.out
#SBATCH --error=/home/infres/tpalagi-24/HandFlow/logs/handmdm_eval/%x_%j.err

set -euo pipefail

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
# DistilBERT is read from the local cache
export HF_HUB_OFFLINE=1

module load python/3.10.12
source ~/.venvs/handflow/bin/activate

cd /home/infres/tpalagi-24/HandFlow

echo "date: $(date) | node: $(hostname)"
echo "commit: $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted change(s)"
echo "args: $*"

python handmdm_visualize.py "$@"
