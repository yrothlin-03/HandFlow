#!/bin/bash
# Step 5 of axis 1: CLIP embeddings of the HandX texts (data/handx_clip_embeddings.py).
# Submit from ~/HandFlow:  mkdir -p logs/handx_clip && sbatch jobs/handx_clip.sbatch
# Output: datasets/handx_clip/text_embeddings/ViT-B/32{.npy,_slice.npy,_index.json}
#SBATCH -p 3090
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --job-name=handx_clip
#SBATCH --output=/home/infres/tpalagi-24/HandFlow/logs/handx_clip/%x_%j.out
#SBATCH --error=/home/infres/tpalagi-24/HandFlow/logs/handx_clip/%x_%j.err

set -euo pipefail

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

module load python/3.10.12
source ~/.venvs/handflow/bin/activate

cd /home/infres/tpalagi-24/HandFlow

echo "date: $(date)"
echo "node: $(hostname)"
echo "commit: $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted change(s)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -m data.handx_clip_embeddings "$@"
