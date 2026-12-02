#!/bin/bash
# Full Part 2 profile: Llama-3.1-8B, cache size x request rate.
# Submit from the greencache_sim directory:   sbatch chpc/profile_llama8b.slurm
#
# 6 cache sizes x 5 rates x 5 min + warm-ups + server start-ups ~= 4 h.
# The sweep is resumable (--resume): if the job hits its time limit, just
# sbatch it again and it picks up at the first missing (cache, rate) point.
#
# Override defaults at submit time, e.g.
#   RATES=0.5,1,2,3 sbatch --export=ALL chpc/profile_llama8b.slurm   # lists with commas: set before sbatch (--export splits on commas)
#   sbatch --mem=200G --export=ALL,TIER=cpu,OUT=results/profile_llama8b_dram.csv chpc/profile_llama8b.slurm   # DRAM tier needs the RAM
#SBATCH --job-name=gc-llama8b
#SBATCH --account=notchpeak-gpu
#SBATCH --partition=notchpeak-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source chpc/common.sh      # sets PY (conda env, or CONTAINER=... image)

MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
CACHE_SIZES=${CACHE_SIZES:-0,10,25,50,100,200}   # GB of KV cache
RATES=${RATES:-0.25,0.5,1,1.5,2}                # req/s; calibrate with the smoke run
BACKEND=${BACKEND:-vllm-lmcache}                # or vllm-prefix (GPU-only prefix cache)
TIER=${TIER:-disk}                              # disk (SSD, paper) | cpu (DRAM, Part 4)
OUT=${OUT:-results/profile_llama8b_${TIER}.csv}
NUM_DOCS=${NUM_DOCS:-400}                       # 400 docs ~= 210 GB working set
DURATION=${DURATION:-300}
WARMUP=${WARMUP:-180}

LOCAL=/scratch/local/$USER/$SLURM_JOB_ID
mkdir -p "$LOCAL" 2>/dev/null || LOCAL=/scratch/general/vast/$USER/lmcache_$SLURM_JOB_ID
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL" 2>/dev/null || true' EXIT

nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv
df -h "$LOCAL"
echo "CPU: $(lscpu | grep 'Model name' | sed 's/.*: *//')"

# Workload: 400 docs x ~4k tokens x 128 KiB/token ~= 210 GB working set, so
# cache sizes 0..200 GB span "no hits" to "almost everything fits".
"${PY[@]}" -u profiling/profile_sweep.py \
    --backend "$BACKEND" \
    --model "$MODEL" \
    --lmcache-tier "$TIER" \
    --max-model-len 8192 \
    --num-docs "$NUM_DOCS" --doc-tokens-min 2000 --doc-tokens-max 6000 \
    --cache-sizes-gb "$CACHE_SIZES" \
    --rates "$RATES" \
    --duration "$DURATION" --warmup "$WARMUP" \
    --cache-dir "$LOCAL/lmcache" \
    --out "$OUT" --resume
