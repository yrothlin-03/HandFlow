#!/bin/bash
# Train HandMDM on our 198D motions (experiments c1-c4, docs/axis1.md §7).
# Submit from ~/HandFlow (arguments go to handmdm_train.py):
#   sbatch --time=01:00:00 jobs/handmdm_train.sbatch --run-dir checkpoints/handmdm198d/speedtest --epochs 1 --max-steps 3000
#   sbatch jobs/handmdm_train.sbatch --datasets bobsl3dt --run-dir checkpoints/handmdm198d/c1 --epochs N
#   sbatch jobs/handmdm_train.sbatch --datasets handx --run-dir checkpoints/handmdm198d/c2 --epochs N
#   sbatch jobs/handmdm_train.sbatch --run-dir checkpoints/handmdm198d/c3 --epochs N
#   sbatch jobs/handmdm_train.sbatch --datasets bobsl3dt --bobsl-train-size K --run-dir checkpoints/handmdm198d/c4 --epochs N
# Killed by the time limit (36 h: QOS maximum per job)? Resubmit the same line with --resume.
#SBATCH -p 3090
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=36:00:00
#SBATCH --job-name=handmdm_train
#SBATCH --output=/home/infres/tpalagi-24/HandFlow/logs/handmdm_train/%x_%j.out
#SBATCH --error=/home/infres/tpalagi-24/HandFlow/logs/handmdm_train/%x_%j.err

set -euo pipefail

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

module load python/3.10.12
source ~/.venvs/handflow/bin/activate

cd /home/infres/tpalagi-24/HandFlow

# Traceability: what ran, where, with which code
echo "date: $(date)"
echo "node: $(hostname)"
echo "commit: $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted change(s)"
echo "args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"

python handmdm_train.py --num-workers 3 "$@"
