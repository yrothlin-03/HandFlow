#!/bin/bash
# PyTorch for the P100 GPUs. Written for HandFlow (no upstream source).
# Our PyTorch (2.14.1, CUDA 13.0) no longer supports them. The same version built for CUDA 12.6 does:
# it is installed in its own folder, and the evaluation jobs put this folder first in PYTHONPATH when
# they run on a P100. Everything else still comes from ~/.venvs/handflow, which is not modified (the
# running trainings use it).
# Run once, on gpu-gw (download only, about 5 GB on scratch):  bash jobs/setup_torch_p100.sh
# Scratch deletes files not read for 30 days: run it again if the folder is gone.
set -euo pipefail

OUT=/scratch/PERSO/tpalagi-24/torch_p100

module load python/3.10.12
source ~/.venvs/handflow/bin/activate

mkdir -p "$OUT" "$OUT.tmp"
TMPDIR="$OUT.tmp" python -m pip install --no-cache-dir --upgrade --target "$OUT" \
    "torch==2.14.1+cu126" "torchvision==0.29.1+cu126" --index-url https://download.pytorch.org/whl/cu126
rm -rf "$OUT.tmp"

# Keep only PyTorch and its CUDA libraries: numpy, setuptools... must stay those of the usual environment
cd "$OUT"
for package in *; do
    case "$package" in
        torch* | functorch* | nvidia* | triton* | cuda*) ;;
        *) rm -rf -- "$package" ;;
    esac
done
cd ~

PYTHONPATH="$OUT" python -c "import torch, torchvision, numpy; print('torch', torch.__version__, torch.__file__); print('torchvision', torchvision.__version__, '| numpy', numpy.__version__, numpy.__file__)"
