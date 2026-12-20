#!/bin/bash
# Merge of the 32 conversion shards (jobs/convert_bobsl3dt.sbatch) into one LMDB.
# Submit right after the array, it waits until every task succeeded:
#   sbatch --dependency=afterok:<ARRAY_JOB_ID> jobs/merge_bobsl3dt.sbatch
#SBATCH -p CPU
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=merge_bobsl3dt
#SBATCH --output=/home/infres/tpalagi-24/HandFlow/logs/convert_bobsl3dt/%x_%j.out
#SBATCH --error=/home/infres/tpalagi-24/HandFlow/logs/convert_bobsl3dt/%x_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1

module load python/3.10.12
source ~/.venvs/handflow/bin/activate

cd /home/infres/tpalagi-24/HandFlow

echo "date: $(date) | node: $(hostname)"
echo "commit: $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted change(s)"

python -m data.convert_bobsl3dt merge --num-shards 32
du -shL datasets/bobsl3dt_198d/lmdb
