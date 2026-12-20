#!/bin/bash
# BOBSL3DT -> HandX 198D, all segments, in 32 shards running in parallel (job array).
# Submit from ~/HandFlow:
#   mkdir -p logs/convert_bobsl3dt && sbatch jobs/convert_bobsl3dt.sbatch
# When every task is COMPLETED (sacct), merge once:
#   srun -p CPU -c 2 --mem=16G --time=04:00:00 python -u -m data.convert_bobsl3dt merge --num-shards 32
# --array and --time must match the speed test (python -m data.convert_bobsl3dt convert --limit 500).
#SBATCH -p CPU
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-31
#SBATCH --job-name=convert_bobsl3dt
#SBATCH --output=/home/infres/tpalagi-24/HandFlow/logs/convert_bobsl3dt/%x_%A_%a.out
#SBATCH --error=/home/infres/tpalagi-24/HandFlow/logs/convert_bobsl3dt/%x_%A_%a.err

set -euo pipefail

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

module load python/3.10.12
source ~/.venvs/handflow/bin/activate

cd /home/infres/tpalagi-24/HandFlow

echo "date: $(date) | node: $(hostname) | shard: $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT"
echo "commit: $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted change(s)"

python -m data.convert_bobsl3dt convert --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$SLURM_ARRAY_TASK_COUNT"
