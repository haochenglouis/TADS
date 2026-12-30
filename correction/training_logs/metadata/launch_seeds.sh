#!/usr/bin/env bash
set -eo pipefail
run=$(cd -- "$(dirname -- "$0")" && pwd)
source /home/ruizhang/miniconda3/etc/profile.d/conda.sh
conda activate ds2-evolved
export HF_HOME=/mnt/data1/ruizhang/hf_cache
export HF_HUB_OFFLINE=1
export WANDB_DISABLED=true
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export NCCL_P2P_LEVEL=NVL
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python "$run/run_seeds.py"
