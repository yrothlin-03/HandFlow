#!/bin/bash
# Effect of the origin of the clips on the HandX judge (handmdm_check_placement.py). CPU only.
# Submit from ~/HandFlow (arguments go to handmdm_check_placement.py):
#   sbatch jobs/handmdm_check_placement.sbatch checkpoints/handmdm/mdm_bobsl3dt_phonology_hms/metrics/handx/val/guidance5.0_epoch299_std/motions_seed1234.npz
#SBATCH -p CPU
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=handmdm_check_placement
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

python handmdm_check_placement.py "$@"
