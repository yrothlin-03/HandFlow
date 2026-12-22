#!/bin/bash
# Evaluate a 198D HandMDM model (c1-c4) with a 198D judge: R@k and FID (handmdm_eval198.py).
# Submit from ~/HandFlow (arguments go to handmdm_eval198.py):
#   1. guidance chosen on val:
#   sbatch jobs/handmdm_eval198.sbatch --run-dir checkpoints/handmdm198d/c2 --dataset handx --split val --judge-dir checkpoints/tmr198d/handx --judge-ckpt epoch=74 --guidance 1 2.5 5 10 15
#   2. then the test, with that guidance only:
#   sbatch jobs/handmdm_eval198.sbatch --run-dir checkpoints/handmdm198d/c2 --dataset handx --split test --judge-dir checkpoints/tmr198d/handx --judge-ckpt epoch=74 --guidance G
#   3. two checkpoints compared on val, to choose the number of epochs (BOBSL3DT annotations need 48G):
#   sbatch --mem=48G jobs/handmdm_eval198.sbatch --run-dir checkpoints/handmdm198d/c1 --ckpt epoch=074 epoch=149 --dataset bobsl3dt --split val --judge-dir checkpoints/tmr198d/bobsl --noise std --guidance 2.5 5 10 15
#   4. the official HandMDM on HandX, which it never saw (zero-shot): --run-dir checkpoints/handmdm/mdm_bobsl3dt_phonology_hms, then as 1 and 2
#   (--noise std: correct size of the sampling noise, see the header of handmdm_eval198.py)
# One hour is enough, and a short job is easier to schedule.
# On a P100 (slower, short queue): sbatch -p P100 --time=04:00:00 ..., after jobs/setup_torch_p100.sh
#SBATCH -p 3090
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --job-name=handmdm_eval198
#SBATCH --output=/home/infres/tpalagi-24/HandFlow/logs/handmdm_eval/%x_%j.out
#SBATCH --error=/home/infres/tpalagi-24/HandFlow/logs/handmdm_eval/%x_%j.err

set -euo pipefail

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
# DistilBERT and CLIP are read from the local cache
export HF_HUB_OFFLINE=1

module load python/3.10.12
source ~/.venvs/handflow/bin/activate

cd /home/infres/tpalagi-24/HandFlow

# Traceability: what ran, where, with which code
echo "date: $(date)"
echo "node: $(hostname)"
echo "commit: $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted change(s)"
echo "args: $*"
GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)
echo "$GPU"
if [[ "$GPU" == *P100* ]]; then  # not supported by our PyTorch: same version built for CUDA 12.6
    export PYTHONPATH=/scratch/PERSO/tpalagi-24/torch_p100
    [[ -d "$PYTHONPATH/torch" ]] || { echo "Run jobs/setup_torch_p100.sh first"; exit 1; }
fi
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"

python handmdm_eval198.py "$@"
