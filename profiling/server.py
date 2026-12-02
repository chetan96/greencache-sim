"""
Launch / stop the inference server for one cache-size configuration, and read
cache-hit statistics back from it (LMCache log lines or Prometheus /metrics).

Backends
--------
vllm-lmcache : vLLM + LMCache (LMCacheConnectorV1). Cache size = LMCache
               storage budget, on local disk (SSD, like the paper) or CPU DRAM.
               cache_gb == 0 -> plain vLLM with all caching disabled.
vllm-prefix  : Fallback if LMCache won't install. vLLM's built-in GPU prefix
               cache, sized with --num-gpu-blocks-override. Caveat: this also
               caps the KV memory available for running requests.
mock         : profiling/mock_server.py, for testing on a laptop (no GPU).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass
class ServerConfig:
    backend: str
    model: str
    cache_gb: float
    port: int = 8000
    log_path: str = "server.log"
    cache_dir: str = "/tmp/lmcache"
    lmcache_tier: str = "disk"          # disk | cpu
    cpu_buffer_gb: float = 2.0          # LMCache DRAM staging buffer for disk tier
    chunk_size: int = 256
    gpu_mem_util: float = 0.90
    max_model_len: int = 8192
    tensor_parallel: int = 1
    gpu_prefix_caching: bool = False    # keep vLLM's own GPU prefix cache on?
    kv_bytes_per_token: float = 131072.0
    block_size: int = 16
    extra_args: list[str] = field(default_factory=list)


# Which vLLM KV connector loads LMCache. vLLM's built-in LMCacheConnectorV1
# imports lmcache.integration.vllm.vllm_v1_adapter, which newer LMCache (0.5+)
# renamed; in that case point vLLM at the connector class LMCache ships itself
# (via kv_connector_module_path). Probed in a subprocess so the harness process
# never imports torch/vLLM. Override with GREENCACHE_KV_CONNECTOR='<json>'.
_CONNECTOR_PROBE = r"""
import importlib, importlib.util, inspect, json, pkgutil
base = {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}
try:
    if importlib.util.find_spec("lmcache.integration.vllm.vllm_v1_adapter"):
        print(json.dumps(base)); raise SystemExit
except ModuleNotFoundError:
    pass
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
import lmcache.integration.vllm as pkg
found = []
for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
    try:
        mod = importlib.import_module(m.name)
    except Exception:
        continue
    for name, cls in inspect.getmembers(mod, inspect.isclass):
        if (cls.__module__ == mod.__name__ and issubclass(cls, KVConnectorBase_V1)
                and cls is not KVConnectorBase_V1):
            found.append((name, mod.__name__))
# prefer the in-process LMCache connector over multi-process / server variants
found.sort(key=lambda t: ("MP" in t[0] or "Multi" in t[0], "V1" not in t[0], len(t[0])))
if found:
    name, mod = found[0]
    base = {"kv_connector": name, "kv_connector_module_path": mod, "kv_role": "kv_both"}
print(json.dumps(base))
"""

_connector_cache: dict | None = None


def lmcache_connector_config() -> dict:
    global _connector_cache
    if os.environ.get("GREENCACHE_KV_CONNECTOR"):
        return json.loads(os.environ["GREENCACHE_KV_CONNECTOR"])
    if _connector_cache is None:
        try:
            out = subprocess.run([sys.executable, "-c", _CONNECTOR_PROBE], capture_output=True,
                                 text=True, timeout=300, check=True).stdout
            _connector_cache = json.loads(out.strip().splitlines()[-1])
        except Exception as e:  # fall back to vLLM's built-in name
            print(f"    [connector probe failed: {e}]", flush=True)
            _connector_cache = {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}
        print(f"    kv connector: {json.dumps(_connector_cache)}", flush=True)
    return _connector_cache


def kv_bytes_per_token_from_model(model: str, dtype_bytes: int = 2) -> float | None:
    """2 (K,V) x layers x kv_heads x head_dim x dtype bytes."""
    try:
        from transformers import AutoConfig  # type: ignore
        c = AutoConfig.from_pretrained(model)
        heads = c.num_attention_heads
        kv_heads = getattr(c, "num_key_value_heads", None) or heads
        head_dim = getattr(c, "head_dim", None) or c.hidden_size // heads
        return float(2 * c.num_hidden_layers * kv_heads * head_dim * dtype_bytes)
    except Exception:
        return None


class ManagedServer:
    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self.proc: subprocess.Popen | None = None
        self.base_url = f"http://127.0.0.1:{cfg.port}"
        self._log_f = None

    # ---------------------------------------------------------------- launch
    def _lmcache_yaml(self, path: Path, disk_dir: Path):
        c = self.cfg
        if c.lmcache_tier == "cpu":
            lines = [f"chunk_size: {c.chunk_size}", "local_cpu: true",
                     f"max_local_cpu_size: {c.cache_gb}"]
        else:
            lines = [f"chunk_size: {c.chunk_size}", "local_cpu: true",
                     f"max_local_cpu_size: {c.cpu_buffer_gb}",
                     f'local_disk: "file://{disk_dir}/"',
                     f"max_local_disk_size: {c.cache_gb}"]
        path.write_text("\n".join(lines) + "\n")

    def command_and_env(self) -> tuple[list[str], dict]:
        c = self.cfg
        env = dict(os.environ)
        if c.backend == "mock":
            cmd = [sys.executable, str(HERE / "mock_server.py"), "--port", str(c.port),
                   "--model", c.model, "--cache-gb", str(c.cache_gb),
                   "--kv-bytes-per-token", str(c.kv_bytes_per_token),
                   "--chunk-size", str(c.chunk_size)]
            return cmd + c.extra_args, env

        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
               "--model", c.model, "--port", str(c.port), "--host", "127.0.0.1",
               "--gpu-memory-utilization", str(c.gpu_mem_util),
               "--max-model-len", str(c.max_model_len),
               "--tensor-parallel-size", str(c.tensor_parallel)]

        if c.backend == "vllm-lmcache":
            cmd.append("--enable-prefix-caching" if c.gpu_prefix_caching
                       else "--no-enable-prefix-caching")
            if c.cache_gb > 0:
                cdir = Path(c.cache_dir)
                disk_dir = cdir / f"disk_{c.cache_gb:g}gb"
                if disk_dir.exists():
                    shutil.rmtree(disk_dir)
                disk_dir.mkdir(parents=True)
                yaml_path = cdir / f"lmcache_{c.cache_gb:g}gb.yaml"
                self._lmcache_yaml(yaml_path, disk_dir)
                env["LMCACHE_CONFIG_FILE"] = str(yaml_path)
                env["LMCACHE_USE_EXPERIMENTAL"] = "True"
                env.setdefault("LMCACHE_LOG_LEVEL", "INFO")
                cmd += ["--kv-transfer-config", json.dumps(lmcache_connector_config())]
        elif c.backend == "vllm-prefix":
            if c.cache_gb > 0:
                blocks = int(c.cache_gb * 1e9 / (c.kv_bytes_per_token * c.block_size))
                cmd += ["--enable-prefix-caching", "--num-gpu-blocks-override", str(blocks),
                        "--block-size", str(c.block_size)]
            else:
                cmd.append("--no-enable-prefix-caching")
        else:
            raise ValueError(f"unknown backend {c.backend}")
        return cmd + c.extra_args, env

    def start(self, timeout_s: float = 900.0):
        cmd, env = self.command_and_env()
        Path(self.cfg.log_path).parent.mkdir(parents=True, exist_ok=True)
        self._log_f = open(self.cfg.log_path, "ab")
        self._log_f.write(("\n===== START " + " ".join(cmd) + "\n").encode())
        self._log_f.flush()
        self.proc = subprocess.Popen(cmd, env=env, stdout=self._log_f,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"server exited with code {self.proc.returncode}; see {self.cfg.log_path}")
            try:
                with urllib.request.urlopen(self.base_url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(2)
        self.stop()
        raise TimeoutError(f"server not ready after {timeout_s}s; see {self.cfg.log_path}")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=60)
            except Exception:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:
                    pass
                self.proc.wait(timeout=30)
        self.proc = None
        if self._log_f:
            self._log_f.close()
            self._log_f = None
        if self.cfg.backend == "vllm-lmcache" and self.cfg.cache_gb > 0:
            shutil.rmtree(Path(self.cfg.cache_dir) / f"disk_{self.cfg.cache_gb:g}gb",
                          ignore_errors=True)

    # ------------------------------------------------------------- hit stats
    def log_offset(self) -> int:
        try:
            return os.path.getsize(self.cfg.log_path)
        except OSError:
            return 0

    def read_log_since(self, offset: int) -> str:
        with open(self.cfg.log_path, "rb") as f:
            f.seek(offset)
            return f.read().decode(errors="replace")

    def scrape_metrics(self) -> dict[str, float]:
        try:
            with urllib.request.urlopen(self.base_url + "/metrics", timeout=10) as r:
                return parse_prometheus(r.read().decode())
        except Exception:
            return {}


# LMCache v1 logs one line per lookup, e.g.
#   "Reqid: cmpl-123-0, Total tokens 4160, LMCache hit tokens: 3840, need to load: 3840"
_LMCACHE_RE = re.compile(
    r"(?:Reqid:\s*(?P<rid>[^,\s]+),\s*)?Total tokens\s+(?P<tot>\d+),\s*"
    r"LMCache hit tokens:\s*(?P<hit>\d+)")


def parse_lmcache_hits(log_text: str) -> tuple[int, int] | None:
    """Return (hit_tokens, total_tokens) from LMCache log lines, deduped by request id."""
    per_req: dict[str, tuple[int, int]] = {}
    anon = []
    for m in _LMCACHE_RE.finditer(log_text):
        pair = (int(m["hit"]), int(m["tot"]))
        if m["rid"]:
            per_req[m["rid"]] = pair     # keep last lookup per request
        else:
            anon.append(pair)
    pairs = list(per_req.values()) + anon
    if not pairs:
        return None
    return sum(p[0] for p in pairs), sum(p[1] for p in pairs)


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum every sample by metric name (labels dropped)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            name_part, val = line.rsplit(" ", 1)
            name = name_part.split("{", 1)[0]
            out[name] = out.get(name, 0.0) + float(val)
        except ValueError:
            continue
    return out


_HIT_METRIC_PAIRS = [
    ("lmcache:num_hit_tokens_total", "lmcache:num_requested_tokens_total"),
    ("lmcache:num_hit_tokens", "lmcache:num_requested_tokens"),
    ("vllm:external_prefix_cache_hits_total", "vllm:external_prefix_cache_queries_total"),
    ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
    ("vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_queries_total"),
]


def hit_rate_from_metrics(before: dict, after: dict) -> tuple[float, str] | None:
    for hit_k, q_k in _HIT_METRIC_PAIRS:
        if hit_k in after and q_k in after:
            dq = after[q_k] - before.get(q_k, 0.0)
            if dq > 0:
                return (after[hit_k] - before.get(hit_k, 0.0)) / dq, f"metrics:{hit_k}"
    return None


if __name__ == "__main__":   # python profiling/server.py  -> show the LMCache connector
    lmcache_connector_config()
