#!/bin/bash
# Quick TinyLlama sweep (~2 h): a small but complete cache x rate grid for the
# mid-project presentation, and a fallback if the Llama-8B run is delayed.
# Runs on any GPU. Submit from the greencache_sim directory:
#     sbatch chpc/profile_tinyllama.slurm
# Resumable: re-submit to continue from the first missing point.
#SBATCH --job-name=gc-tiny
#SBATCH --account=notchpeak-gpu
#SBATCH --partition=notchpeak-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source chpc/common.sh      # sets PY (conda env, or CONTAINER=... image)

CACHE_SIZES=${CACHE_SIZES:-0,1,2,4,6,10}   # GB; working set ~8.4 GB
RATES=${RATES:-2,4,8,16,24}                # req/s; TinyLlama prefill is fast
BACKEND=${BACKEND:-vllm-lmcache}                # or vllm-prefix (GPU-only prefix cache)
TIER=${TIER:-disk}
OUT=${OUT:-results/profile_tinyllama_${TIER}.csv}
DURATION=${DURATION:-180}
WARMUP=${WARMUP:-120}

LOCAL=/scratch/local/$USER/$SLURM_JOB_ID
mkdir -p "$LOCAL" 2>/dev/null || LOCAL=/scratch/general/vast/$USER/lmcache_$SLURM_JOB_ID
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL" 2>/dev/null || true' EXIT

nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv
df -h "$LOCAL"
echo "CPU: $(lscpu | grep 'Model name' | sed 's/.*: *//')"

# 300 docs x ~1250 tokens x 22 KiB/token ~= 8.4 GB working set (2k context).
"${PY[@]}" -u profiling/profile_sweep.py \
    --backend "$BACKEND" \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --lmcache-tier "$TIER" \
    --max-model-len 2048 \
    --num-docs 300 --doc-tokens-min 800 --doc-tokens-max 1700 \
    --cache-sizes-gb "$CACHE_SIZES" \
    --rates "$RATES" \
    --duration "$DURATION" --warmup "$WARMUP" \
    --cache-dir "$LOCAL/lmcache" \
    --out "$OUT" --resume
