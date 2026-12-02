#!/bin/bash
# Pull the official vLLM + LMCache image as an Apptainer .sif (no GPU needed;
# ~15-20 min, ~10-15 GB). Run inside a CPU job, not on the login node:
#     bash chpc/pull_container.sh
# A specific tag (one .sif per tag):
#     TAG=v0.4.3 bash chpc/pull_container.sh
# Then add CONTAINER=... to any Slurm script, e.g.
#     sbatch --export=ALL,CONTAINER=/scratch/general/vast/$USER/containers/vllm-lmcache.sif chpc/smoke_tinyllama.slurm
set -euo pipefail
module load apptainer
SB=/scratch/general/vast/$USER
TAG=${TAG:-latest}
IMAGE=${IMAGE:-docker://lmcache/vllm-openai:$TAG}
export APPTAINER_CACHEDIR=$SB/apptainer_cache
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$SB/apptainer_tmp}
mkdir -p "$SB/containers" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
if [ "$TAG" = latest ]; then SIF=$SB/containers/vllm-lmcache.sif
else SIF=$SB/containers/vllm-lmcache-$TAG.sif; fi

[ -f "$SIF" ] || apptainer pull "$SIF" "$IMAGE"
apptainer exec --cleanenv "$SIF" python3 - <<'EOF'
import vllm, torch
print("vllm", vllm.__version__, "| torch", torch.__version__, "| CUDA", torch.version.cuda)
import importlib.metadata as md, glob, os, lmcache
print("lmcache", md.version("lmcache"))
d = os.path.dirname(lmcache.__file__)
print("compiled ops:", [os.path.relpath(f, d) for f in glob.glob(d + "/**/*.so", recursive=True)])
print("lmcache vllm integration:", sorted(os.listdir(d + "/integration/vllm")))
import importlib.util
ok = importlib.util.find_spec("lmcache.integration.vllm.vllm_v1_adapter") is not None
print("in-process adapter (lmcache.integration.vllm.vllm_v1_adapter):",
      "present -> GOOD for our harness" if ok else "MISSING (LMCache 0.5+ is server-mode only)")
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
