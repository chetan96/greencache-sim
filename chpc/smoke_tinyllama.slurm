#!/bin/bash
# ~30 min smoke test: proves vLLM + LMCache + power sampling work on the node.
# Submit from the greencache_sim directory:   sbatch chpc/smoke_tinyllama.slurm
#
# Account/partition: run `myallocation` on CHPC to see yours. General GPU
# access is typically account=<cluster>-gpu partition=<cluster>-gpu.
#SBATCH --job-name=gc-smoke
#SBATCH --account=notchpeak-gpu
#SBATCH --partition=notchpeak-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source chpc/common.sh      # sets PY (conda env, or CONTAINER=... image)

# Node-local SSD if the node has one (the paper's cache lives on SSD)
LOCAL=/scratch/local/$USER/$SLURM_JOB_ID
mkdir -p "$LOCAL" 2>/dev/null || LOCAL=/scratch/general/vast/$USER/lmcache_$SLURM_JOB_ID
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL" 2>/dev/null || true' EXIT

nvidia-smi
df -h "$LOCAL"

"${PY[@]}" -u profiling/profile_sweep.py \
    --backend vllm-lmcache \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --max-model-len 2048 \
    --num-docs 100 --doc-tokens-min 800 --doc-tokens-max 1700 \
    --cache-sizes-gb 0,2 \
    --rates 2,8 \
    --duration 90 --warmup 60 \
    --cache-dir "$LOCAL/lmcache" \
    --out results/smoke_tinyllama.csv --resume

echo "--- result ---"
column -s, -t < results/smoke_tinyllama.csv | cut -c1-200
