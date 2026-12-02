# Sourced by the Slurm scripts (from the repo root). Sets PY to the command that
# runs Python with vLLM + LMCache available:
#   - default: the conda env made by chpc/setup_env.sh
#   - CONTAINER=/path/to/image.sif: an Apptainer image with vLLM + LMCache
#     prebuilt (e.g. docker://lmcache/vllm-openai), see chpc/pull_container.sh
SB=/scratch/general/vast/$USER

if [ -n "${CONTAINER:-}" ]; then
    module load apptainer
    [ -f "$CONTAINER" ] || { echo "CONTAINER=$CONTAINER not found"; exit 1; }
    # --cleanenv keeps the host conda env out; pass only what we need.
    export APPTAINERENV_HF_HOME=$SB/hf_cache
    export APPTAINERENV_XDG_CACHE_HOME=$SB/cache
    export APPTAINERENV_VLLM_CACHE_ROOT=$SB/cache/vllm
    export APPTAINERENV_TRITON_CACHE_DIR=$SB/cache/triton
    export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$SB/cache/inductor
    export APPTAINERENV_FLASHINFER_WORKSPACE_BASE=$SB/cache
    BINDS=$SB
    [ -d /scratch/local ] && BINDS=$BINDS,/scratch/local
    PY=(apptainer exec --nv --cleanenv --bind "$BINDS" "$CONTAINER" python3)
    echo "running inside container $CONTAINER"
    "${PY[@]}" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"
else
    source ~/.greencache_env
    PY=(python)
fi
