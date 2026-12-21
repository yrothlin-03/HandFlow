#!/bin/bash
# Train our 198D retrieval model (TMR architecture, = THMR in the HandX format).
# Submit from ~/HandFlow (arguments go to tmr_train.py); default: BOBSL3DT + HandX (common judge):
#   sbatch jobs/tmr_train.sbatch --run-dir checkpoints/tmr198d/speedtest --epochs 1 --max-steps 2000 --eval-test
#   sbatch jobs/tmr_train.sbatch --run-dir checkpoints/tmr198d/common --epochs 10 --eval-test
#   sbatch jobs/tmr_train.sbatch --datasets bobsl3dt --run-dir checkpoints/tmr198d/bobsl --epochs 10 --eval-test
# Killed by the time limit (36 h: QOS maximum per job, although the partition allows 2 days)?
# Resubmit the same line with --resume: it restarts after the last epoch.
# Short jobs (eval): sbatch --time=01:00:00 jobs/tmr_train.sbatch ... (sbatch options override the #SBATCH lines)
#SBATCH -p 3090
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=36:00:00
#SBATCH --job-name=tmr_train
#SBATCH --output=/home/infres/tpalagi-24/HandFlow/logs/tmr_train/%x_%j.out
#SBATCH --error=/home/infres/tpalagi-24/HandFlow/logs/tmr_train/%x_%j.err

set -euo pipefail

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
# DistilBERT and all-mpnet-base-v2 are read from the local cache (downloaded beforehand on gpu-gw)
export HF_HUB_OFFLINE=1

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

python tmr_train.py --num-workers 3 "$@"
