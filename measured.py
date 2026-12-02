"""
Carbon simulation driven by a profile measured on CHPC
(profiling/profile_sweep.py CSV), instead of the synthetic profile.

Why a fleet model: on the measured profiles, the cache barely changes power at
a fixed request rate (the GPU decodes continuously either way). What it does
change is how many requests per second one GPU can serve within the latency
SLO. So each hour we serve the total load R with the fewest GPUs that keep
every GPU within its SLO capacity for the chosen cache size:

    n(c)  = ceil(R / r_max(c))          r_max = highest measured rate whose
                                        p90 TTFT and p90 TPOT meet the SLO
    P(c)  = n(c) * power(c, R / n(c))   power interpolated over measured rates
    carbon = operational(P, CI) + n(c) * embodied(1 GPU slice + c GB cache)

The p90 latency is the paper's "90% SLO attainment" criterion. Embodied
carbon is attributed only to GPUs in use that hour (idle capacity is assumed
to serve other work), the same assumption the paper makes for cache capacity.

Strategies: no cache (c = 0), full cache (largest measured c), and
GreenCache (the c with the lowest carbon each hour).
"""

import csv
import math
import statistics
from dataclasses import dataclass

from carbon_model import CHPC_HARDWARE, HardwareSpec, interval_carbon
from data_loaders import generate_hourly_ci, generate_hourly_load


@dataclass
class MeasuredPoint:
    cache_gb: float
    rate: float
    avg_ttft: float
    p90_ttft: float
    avg_tpot: float
    p90_tpot: float
    gpu_power_w: float
    cpu_power_w: float
    hit_rate: float


def load_measured_profile(path: str) -> list[MeasuredPoint]:
    """Read a profile_sweep.py CSV (one row per cache size x request rate)."""
    with open(path) as f:
        return [MeasuredPoint(
            cache_gb=float(r["cache_size_gb"]),
            rate=float(r["request_rate"]),
            avg_ttft=float(r["avg_ttft"]),
            p90_ttft=float(r["p90_ttft"]),
            avg_tpot=float(r["avg_tpot"]),
            p90_tpot=float(r["p90_tpot"]),
            gpu_power_w=float(r["gpu_power_w"]),
            cpu_power_w=float(r["cpu_power_w"]),
            hit_rate=float(r["hit_rate"]),
        ) for r in csv.DictReader(f)]


class MeasuredProfile:
    """
    Power and SLO capacity per cache size, from measured points.

    Power charged to one GPU = measured GPU power + cpu_share x CPU package
    power. RAPL reads the whole socket, shared with other jobs and differing
    between nodes, so the CPU term uses the median over all points (a constant)
    times the share of cores the job held (default 8 of 64).
    """

    def __init__(self, points: list[MeasuredPoint], cpu_share: float = 8 / 64,
                 ttft_slo: float = 2.5, tpot_slo: float = 0.2,
                 pool_power: bool = True):
        self.points = points
        self.cpu_w = cpu_share * statistics.median(p.cpu_power_w for p in points)
        self.ttft_slo, self.tpot_slo = ttft_slo, tpot_slo
        self.by_cache: dict[float, list[MeasuredPoint]] = {}
        for p in points:
            self.by_cache.setdefault(p.cache_gb, []).append(p)
        for pts in self.by_cache.values():
            pts.sort(key=lambda p: p.rate)
        self.cache_sizes = sorted(self.by_cache)
        # At a fixed rate, measured GPU power differs between cache sizes by
        # only ~1-2 W (noise). Pooling uses the mean over cache sizes at each
        # rate, so the optimizer is not steered by that noise.
        self.pool_power = pool_power
        self.pooled: list[tuple[float, float]] = []
        rates = sorted({p.rate for p in points})
        for r in rates:
            ws = [p.gpu_power_w for p in points if p.rate == r]
            self.pooled.append((r, sum(ws) / len(ws)))

    def meets_slo(self, p: MeasuredPoint) -> bool:
        return p.p90_ttft <= self.ttft_slo and p.p90_tpot <= self.tpot_slo

    def max_rate(self, cache_gb: float) -> float:
        """Highest measured rate such that it and every lower rate meet the SLO
        (0 if even the lowest rate misses it)."""
        best = 0.0
        for p in self.by_cache[cache_gb]:
            if not self.meets_slo(p):
                break
            best = p.rate
        return best

    def power(self, cache_gb: float, rate: float) -> float:
        """Watts for one GPU serving `rate` req/s: linear between measured
        rates, clamped to the end points outside them."""
        pts = (self.pooled if self.pool_power else
               [(p.rate, p.gpu_power_w) for p in self.by_cache[cache_gb]])
        if rate <= pts[0][0]:
            g = pts[0][1]
        elif rate >= pts[-1][0]:
            g = pts[-1][1]
        else:
            for (ra, wa), (rb, wb) in zip(pts, pts[1:]):
                if ra <= rate <= rb:
                    g = wa + (rate - ra) / (rb - ra) * (wb - wa)
                    break
        return g + self.cpu_w


@dataclass
class FleetHour:
    hour: int
    ci: float
    total_rate: float
    cache_gb: float
    gpus: int
    power_w: float
    operational: float      # gCO2e for the hour
    embodied_cache: float
    embodied_other: float

    @property
    def total(self) -> float:
        return self.operational + self.embodied_cache + self.embodied_other

    @property
    def prompts(self) -> float:
        return self.total_rate * 3600


def fleet_hour(prof: MeasuredProfile, cache_gb: float, total_rate: float,
               ci: float, hw: HardwareSpec, hour: int = 0):
    """Carbon for serving total_rate for one hour with cache_gb per GPU, or
    None if this cache size cannot meet the SLO at any measured rate."""
    rmax = prof.max_rate(cache_gb)
    if rmax <= 0:
        return None
    n = max(1, math.ceil(total_rate / rmax - 1e-9))
    p_gpu = prof.power(cache_gb, total_rate / n)
    one = interval_carbon(p_gpu, ci, cache_gb / 1000.0, hw)   # gCO2e, 1 GPU, 1 h
    return FleetHour(hour, ci, total_rate, cache_gb, n, n * p_gpu,
                     n * one["operational"], n * one["embodied_ssd"],
                     n * one["embodied_other"])


def simulate_measured(prof: MeasuredProfile, ci_trace, load_trace,
                      hw: HardwareSpec = CHPC_HARDWARE) -> dict:
    """24 h (or any length) simulation of the three strategies."""
    full = max(prof.cache_sizes)
    out = {"no_cache": [], "full_cache": [], "greencache": []}
    for h, (ci, rate) in enumerate(zip(ci_trace, load_trace)):
        if rate <= 0:
            continue
        options = [fh for c in prof.cache_sizes
                   if (fh := fleet_hour(prof, c, rate, ci, hw, h)) is not None]
        by_c = {o.cache_gb: o for o in options}
        out["no_cache"].append(by_c[0.0])
        out["full_cache"].append(by_c[full])
        out["greencache"].append(min(options, key=lambda o: o.total))
    return out


def summarize(sim: dict) -> dict:
    s = {}
    for k, hours in sim.items():
        total = sum(h.total for h in hours)
        prompts = sum(h.prompts for h in hours)
        s[k] = {
            "g_per_prompt": total / prompts,
            "operational_g": sum(h.operational for h in hours),
            "embodied_cache_g": sum(h.embodied_cache for h in hours),
            "embodied_other_g": sum(h.embodied_other for h in hours),
            "gpu_hours": sum(h.gpus for h in hours),
            "energy_kwh": sum(h.power_w for h in hours) / 1000.0,
            "cache_gb_per_hour": [h.cache_gb for h in hours],
        }
    nc = s["no_cache"]["g_per_prompt"]
    s["full_vs_none_pct"] = 100 * (s["full_cache"]["g_per_prompt"] / nc - 1)
    s["gc_vs_none_pct"] = 100 * (s["greencache"]["g_per_prompt"] / nc - 1)
    s["gc_vs_full_pct"] = 100 * (s["greencache"]["g_per_prompt"]
                                 / s["full_cache"]["g_per_prompt"] - 1)
    return s


def run_measured(profile_csv: str, grid: str = "ES", peak_rate: float = 64.0,
                 hours: int = 24, hw: HardwareSpec = CHPC_HARDWARE,
                 **profile_kw) -> dict:
    prof = MeasuredProfile(load_measured_profile(profile_csv), **profile_kw)
    sim = simulate_measured(prof, generate_hourly_ci(grid, hours),
                            generate_hourly_load(peak_rate, hours), hw)
    return summarize(sim)
