#!/bin/bash
# Reproduce HandMDM Table 2 (last row, test_unseen): R@k and FID with THMR.
# Submit from ~/HandFlow:  mkdir -p logs/handmdm_eval && sbatch jobs/handmdm_eval.sbatch
# Corrected sampling noise (--noise std), official model: guidance chosen on val, then one pass on the test:
#   sbatch --mem=48G jobs/handmdm_eval.sbatch --dataset bobsl3dt --split val --noise variance std --guidance 1 2.5 5 10 15 20
#   sbatch jobs/handmdm_eval.sbatch --split test_seen --noise std --guidance G --seed 1234 1235 1236 1237 1238
# On a P100 (slower, short queue): sbatch -p P100 --time=04:00:00 ..., after jobs/setup_torch_p100.sh
#SBATCH -p 3090
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --job-name=handmdm_eval_table2
#SBATCH --output=/home/infres/tpalagi-24/HandFlow/logs/handmdm_eval/%x_%j.out
#SBATCH --error=/home/infres/tpalagi-24/HandFlow/logs/handmdm_eval/%x_%j.err

set -euo pipefail

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
# DistilBERT and CLIP are read from the local cache (downloaded beforehand on gpu-gw)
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

python handmdm_eval.py "$@"
