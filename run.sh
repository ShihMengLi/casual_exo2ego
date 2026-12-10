#!/usr/bin/env bash
set -euo pipefail
project="$PWD"
scratch="$project/scratch"
mkdir -p "$scratch/cache" "$scratch/tmp"
export TMPDIR="$scratch/tmp" TMP="$scratch/tmp" TEMP="$scratch/tmp"
export XDG_CACHE_HOME="$scratch/cache" XDG_CONFIG_HOME="$scratch/cache/config"
export HF_HOME="$scratch/cache/huggingface" TORCH_HOME="$scratch/cache/torch"
export NUMBA_CACHE_DIR="$scratch/cache/numba" MPLCONFIGDIR="$scratch/cache/matplotlib"
export CUDA_CACHE_PATH="$scratch/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$scratch/cache/inductor"
export TRITON_CACHE_DIR="$scratch/cache/triton"
export PYTHONPATH="$project/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MOMENTUM_ENABLED=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export H3_CONTROL_ATTENTION_BACKEND=sdpa CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
case "${1:-}" in
    assets) shift; exec python -B "$project/scripts/asset_inventory.py" "$@" ;;
    *) exec python -B -m casual_exo2ego.pipeline "$@" ;;
esac
