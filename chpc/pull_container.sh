#!/bin/bash
# Pull the official vLLM + LMCache image as an Apptainer .sif (no GPU needed;
# ~15-20 min, ~10-15 GB). Run inside a CPU job, not on the login node:
#     bash chpc/pull_container.sh
# Then add CONTAINER=... to any Slurm script, e.g.
#     sbatch --export=ALL,CONTAINER=/scratch/general/vast/$USER/containers/vllm-lmcache.sif chpc/smoke_tinyllama.slurm
set -euo pipefail
module load apptainer
SB=/scratch/general/vast/$USER
IMAGE=${IMAGE:-docker://lmcache/vllm-openai:latest}
export APPTAINER_CACHEDIR=$SB/apptainer_cache
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$SB/apptainer_tmp}
mkdir -p "$SB/containers" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
SIF=$SB/containers/vllm-lmcache.sif

[ -f "$SIF" ] || apptainer pull "$SIF" "$IMAGE"
apptainer exec --cleanenv "$SIF" python3 - <<'EOF'
import vllm, torch
print("vllm", vllm.__version__, "| torch", torch.__version__, "| CUDA", torch.version.cuda)
import importlib.metadata as md, glob, os, lmcache
print("lmcache", md.version("lmcache"))
d = os.path.dirname(lmcache.__file__)
print("compiled ops:", [os.path.relpath(f, d) for f in glob.glob(d + "/**/*.so", recursive=True)])
print("lmcache vllm integration:", sorted(os.listdir(d + "/integration/vllm")))
try:   # which LMCache connector names does this vLLM know?
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    print("vllm connectors:", [k for k in KVConnectorFactory._registry if "LMCache" in k])
except Exception as e:
    print("could not list vllm connectors:", e)
print("lmcache OK (CUDA kernels load only on a GPU node; the smoke test checks them)")
import aiohttp, transformers  # noqa: F401  (load generator deps)
print("harness deps OK")
EOF
echo "CONTAINER=$SIF"
