#!/bin/bash
# HandMDM Table 2 over 5 seeds (job array: one job per seed, run in parallel).
# Submit from ~/HandFlow:
#   mkdir -p logs/handmdm_eval
#   sbatch jobs/handmdm_eval_seeds.sbatch                       # test_unseen (87)
#   sbatch jobs/handmdm_eval_seeds.sbatch --split test_seen     # test_seen (722)
# Then: python handmdm_eval_aggregate.py --split test_unseen (or test_seen)
#SBATCH -p 3090
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --job-name=handmdm_eval_seeds
#SBATCH --output=/home/infres/tpalagi-24/HandFlow/logs/handmdm_eval/%x_%A_%a.out
#SBATCH --error=/home/infres/tpalagi-24/HandFlow/logs/handmdm_eval/%x_%A_%a.err

set -euo pipefail

# 1234 is the seed of the HandMDM run (already evaluated on test_unseen: its cache is reused)
SEEDS=(1234 1235 1236 1237 1238)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1

module load python/3.10.12
source ~/.venvs/handflow/bin/activate

cd /home/infres/tpalagi-24/HandFlow

echo "date: $(date)"
echo "node: $(hostname)"
echo "commit: $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted change(s)"
echo "seed: $SEED | args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python handmdm_eval.py --seed "$SEED" "$@"
