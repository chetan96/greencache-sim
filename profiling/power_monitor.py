"""
Background power sampling during a profiling window.

GPU: NVML (pynvml / nvidia-ml-py, installed with vLLM) or `nvidia-smi` fallback.
CPU: Linux RAPL energy counters (/sys/class/powercap). These are often root-only
     on shared clusters; in that case a fixed estimate (--cpu-power-w) is used.
Other (DRAM, SSD, fans, ...): a fixed static term (--static-power-w).
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass


@dataclass
class PowerReading:
    gpu_w: float
    cpu_w: float
    static_w: float
    gpu_source: str
    cpu_source: str
    num_samples: int
    duration_s: float

    @property
    def total_w(self) -> float:
        return self.gpu_w + self.cpu_w + self.static_w


class _GPUSampler:
    def __init__(self):
        self.mode = "none"
        self._nvml = None
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handles = [
                pynvml.nvmlDeviceGetHandleByIndex(i)
                for i in range(pynvml.nvmlDeviceGetCount())
            ]
            if self._handles:
                self.mode = "nvml"
        except Exception:
            self._nvml = None
        if self.mode == "none" and shutil.which("nvidia-smi"):
            self.mode = "nvidia-smi"

    def sample(self) -> float | None:
        """Total power over all visible GPUs, in watts."""
        if self.mode == "nvml":
            return sum(self._nvml.nvmlDeviceGetPowerUsage(h) for h in self._handles) / 1000.0
        if self.mode == "nvidia-smi":
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout
                vals = [float(x) for x in out.split() if x.replace(".", "", 1).isdigit()]
                return sum(vals) if vals else None
            except Exception:
                return None
        return None


class _RAPL:
    """Package-level CPU energy via powercap (intel-rapl; AMD exposes the same path)."""

    def __init__(self):
        self.domains = []
        for d in glob.glob("/sys/class/powercap/intel-rapl:*"):
            if d.count(":") != 1:   # top-level package domains only
                continue
            e, m = os.path.join(d, "energy_uj"), os.path.join(d, "max_energy_range_uj")
            try:
                with open(e) as f:
                    int(f.read())
                with open(m) as f:
                    mx = int(f.read())
                self.domains.append((e, mx))
            except (OSError, ValueError):
                pass

    @property
    def available(self) -> bool:
        return bool(self.domains)

    def read(self) -> list[int]:
        vals = []
        for e, _ in self.domains:
            with open(e) as f:
                vals.append(int(f.read()))
        return vals

    def delta_j(self, start: list[int], end: list[int]) -> float:
        tot = 0
        for (s, e), (_, mx) in zip(zip(start, end), self.domains):
            tot += e - s if e >= s else e + mx - s
        return tot / 1e6


class PowerMonitor:
    def __init__(self, interval_s: float = 0.5, cpu_power_w: float = 0.0,
                 static_power_w: float = 0.0, fallback_gpu_power_w: float = 0.0):
        self.interval = interval_s
        self.cpu_est = cpu_power_w
        self.static = static_power_w
        self.fallback_gpu = fallback_gpu_power_w
        self.gpu = _GPUSampler()
        self.rapl = _RAPL()
        self._samples: list[float] = []
        self._stop = threading.Event()
        self._thread = None

    def describe(self) -> str:
        cpu = "rapl" if self.rapl.available else f"estimate({self.cpu_est} W)"
        return f"gpu={self.gpu.mode} cpu={cpu} static={self.static} W"

    def _loop(self):
        while not self._stop.is_set():
            v = self.gpu.sample()
            if v is not None:
                self._samples.append(v)
            self._stop.wait(self.interval)

    def start(self):
        self._samples = []
        self._stop.clear()
        self._t0 = time.time()
        self._rapl0 = self.rapl.read() if self.rapl.available else None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> PowerReading:
        self._stop.set()
        self._thread.join(timeout=10)
        dur = max(time.time() - self._t0, 1e-9)
        if self._samples:
            gpu_w, gsrc = sum(self._samples) / len(self._samples), self.gpu.mode
        else:
            gpu_w, gsrc = self.fallback_gpu, "estimate"
        if self._rapl0 is not None:
            cpu_w = self.rapl.delta_j(self._rapl0, self.rapl.read()) / dur
            csrc = "rapl"
        else:
            cpu_w, csrc = self.cpu_est, "estimate"
        return PowerReading(gpu_w, cpu_w, self.static, gsrc, csrc, len(self._samples), dur)
