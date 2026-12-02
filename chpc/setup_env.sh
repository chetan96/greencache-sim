#!/bin/bash
# One-time environment setup on CHPC. Run on a login node:
#     bash chpc/setup_env.sh
# Creates a conda env with vLLM + LMCache. Everything large (env, conda/pip
# package caches, HF models, vLLM/torch/triton compile caches) goes to scratch,
# because the CHPC home quota is small. Scratch is purged after ~60 days of no
# access; if the env disappears, just re-run this script.
set -euo pipefail

SCRATCH_BASE=${SCRATCH_BASE:-/scratch/general/vast/$USER}
ENV_PREFIX=${ENV_PREFIX:-$SCRATCH_BASE/envs/greencache}   # ~10 GB
HF_HOME=${HF_HOME:-$SCRATCH_BASE/hf_cache}
CACHE_BASE=$SCRATCH_BASE/cache
mkdir -p "$SCRATCH_BASE" "$HF_HOME" "$(dirname "$ENV_PREFIX")" "$CACHE_BASE"
export CONDA_PKGS_DIRS=$SCRATCH_BASE/conda_pkgs
export PIP_CACHE_DIR=$CACHE_BASE/pip
export XDG_CACHE_HOME=$CACHE_BASE

# --- conda: CHPC module if present, otherwise a personal Miniforge ----------
if module load miniforge3 2>/dev/null || module load miniconda3 2>/dev/null; then
    echo "using CHPC conda module"
elif [ -x "$HOME/miniforge3/bin/conda" ]; then
    echo "using ~/miniforge3"
else
    echo "installing Miniforge into ~/miniforge3"
    curl -L -o /tmp/miniforge_$USER.sh \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash /tmp/miniforge_$USER.sh -b -p "$HOME/miniforge3"
    rm /tmp/miniforge_$USER.sh
fi
[ -x "$HOME/miniforge3/bin/conda" ] && source "$HOME/miniforge3/etc/profile.d/conda.sh" \
    || eval "$(conda shell.bash hook)"

if [ ! -d "$ENV_PREFIX" ]; then
    conda create -y -p "$ENV_PREFIX" python=3.11
fi
conda activate "$ENV_PREFIX"

# Installing both in one resolve lets pip pick an LMCache build that matches
# the torch version vLLM pulls in.
pip install --upgrade pip
pip install vllm lmcache pulp
conda clean -afy >/dev/null || true

# --- sanity checks (no GPU needed) ------------------------------------------
python - <<'EOF'
import vllm, torch
print("vllm", vllm.__version__, "| torch", torch.__version__, "| CUDA", torch.version.cuda)
try:
    import lmcache
    from lmcache.integration.vllm import vllm_v1_adapter  # noqa: F401
    import lmcache.c_ops  # noqa: F401  (compiled CUDA kernels; loaded lazily by vLLM)
    print("lmcache OK", getattr(lmcache, "__version__", ""))
except Exception as e:
    print("!! LMCache import failed:", e)
    print("   -> use --backend vllm-prefix as a fallback, or pin versions from the")
    print("      LMCache docs' compatibility table (pip install 'vllm==X' 'lmcache==Y')")
EOF

cat > "$HOME/.greencache_env" <<EOF
# sourced by the Slurm scripts
[ -x "\$HOME/miniforge3/bin/conda" ] && source "\$HOME/miniforge3/etc/profile.d/conda.sh" \\
    || { module load miniforge3 2>/dev/null || module load miniconda3; eval "\$(conda shell.bash hook)"; }
conda activate $ENV_PREFIX
export HF_HOME=$HF_HOME
# keep every cache off the (small) home quota
export CONDA_PKGS_DIRS=$SCRATCH_BASE/conda_pkgs
export XDG_CACHE_HOME=$CACHE_BASE
export PIP_CACHE_DIR=$CACHE_BASE/pip
export VLLM_CACHE_ROOT=$CACHE_BASE/vllm
export TRITON_CACHE_DIR=$CACHE_BASE/triton
export TORCHINDUCTOR_CACHE_DIR=$CACHE_BASE/inductor
export FLASHINFER_WORKSPACE_BASE=$CACHE_BASE
EOF

echo
echo "Done. Env: $ENV_PREFIX   HF cache: $HF_HOME"
echo "Next (Llama is gated: accept the license on huggingface.co first):"
echo "  source ~/.greencache_env"
echo "  hf auth login           # or: huggingface-cli login"
echo "  hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0"
echo "  hf download meta-llama/Llama-3.1-8B-Instruct --exclude 'original/*'"
