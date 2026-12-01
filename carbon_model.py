"""
Carbon emission model for LLM serving with caching.
Implements the carbon accounting from the GreenCache paper.

Key insight: in a continuous-batching LLM server, the server runs at some
average power P (which depends on cache_size and load). Total energy for
an interval is P × time, shared across all prompts. Caching slightly
reduces average power (less prefill compute) but the savings are modest
because the server stays loaded. The SSD embodied carbon is a fixed cost
for the interval, also shared across prompts.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class HardwareSpec:
    """Embodied carbon and lifetime for each server component."""
    gpu_embodied_kgco2e: float = 106.4    # 4×L40 total
    gpu_count: int = 4
    cpu_embodied_kgco2e: float = 9.3      # AMD 7453
    mem_embodied_kgco2e: float = 30.8     # 512 GB DDR4
    ssd_embodied_kgco2e_per_tb: float = 30.0  # paper default

    lifetime_years: float = 5.0

    gpu_lifetime_years: Optional[float] = None
    cpu_lifetime_years: Optional[float] = None
    mem_lifetime_years: Optional[float] = None
    ssd_lifetime_years: Optional[float] = None

    def __post_init__(self):
        if self.gpu_lifetime_years is None:
            self.gpu_lifetime_years = self.lifetime_years
        if self.cpu_lifetime_years is None:
            self.cpu_lifetime_years = self.lifetime_years
        if self.mem_lifetime_years is None:
            self.mem_lifetime_years = self.lifetime_years
        if self.ssd_lifetime_years is None:
            self.ssd_lifetime_years = self.lifetime_years

    @property
    def total_non_storage_embodied(self) -> float:
        return (self.gpu_embodied_kgco2e +
                self.cpu_embodied_kgco2e +
                self.mem_embodied_kgco2e)

    def ssd_embodied_for_size(self, size_tb: float) -> float:
        """Embodied carbon for a given SSD allocation (Eq 4). Returns kgCO2e."""
        return size_tb * self.ssd_embodied_kgco2e_per_tb


# Paper's platform from Table 1
PAPER_HARDWARE = HardwareSpec(
    gpu_embodied_kgco2e=106.4,
    gpu_count=4,
    cpu_embodied_kgco2e=9.3,
    mem_embodied_kgco2e=30.8,
    ssd_embodied_kgco2e_per_tb=30.0,
    lifetime_years=5.0,
)

# Scaled-down for CHPC (1 GPU, less memory)
CHPC_HARDWARE = HardwareSpec(
    gpu_embodied_kgco2e=26.6,   # 1×L40
    gpu_count=1,
    cpu_embodied_kgco2e=9.3,
    mem_embodied_kgco2e=15.4,   # 256 GB
    ssd_embodied_kgco2e_per_tb=30.0,
    lifetime_years=5.0,
)


HOURS_PER_YEAR = 8760.0
SECONDS_PER_HOUR = 3600.0


def lifetime_seconds(years: float) -> float:
    return years * HOURS_PER_YEAR * SECONDS_PER_HOUR


def energy_kwh(power_watts: float, duration_seconds: float) -> float:
    return (power_watts * duration_seconds) / (1000.0 * SECONDS_PER_HOUR)


def interval_carbon(
    avg_power_watts: float,
    ci_gco2e_per_kwh: float,
    cache_size_tb: float,
    hardware: HardwareSpec,
    interval_seconds: float = 3600.0,
) -> dict:
    """
    Total carbon for a serving interval (e.g. 1 hour).

    Operational: avg_power × interval × CI.
    Embodied: (interval / lifetime) × embodied_carbon (SSD + other).

    Returns gCO2e breakdown.
    """
    e = energy_kwh(avg_power_watts, interval_seconds)
    op = e * ci_gco2e_per_kwh

    ssd_lt = lifetime_seconds(hardware.ssd_lifetime_years)
    ssd_emb = (interval_seconds / ssd_lt) * hardware.ssd_embodied_for_size(cache_size_tb) * 1000.0

    other_lt = lifetime_seconds(hardware.lifetime_years)
    other_emb = (interval_seconds / other_lt) * hardware.total_non_storage_embodied * 1000.0

    return {
        "operational": op,
        "embodied_ssd": ssd_emb,
        "embodied_other": other_emb,
        "total": op + ssd_emb + other_emb,
    }


def per_prompt_carbon(
    avg_power_watts: float,
    ci_gco2e_per_kwh: float,
    cache_size_tb: float,
    hardware: HardwareSpec,
    request_rate: float,
    interval_seconds: float = 3600.0,
) -> dict:
    """
    Per-prompt carbon = interval carbon / num_prompts.

    avg_power_watts: system average power for this (cache_size, rate) config.
        In a continuous-batching server, caching slightly reduces average power
        because prefill compute is replaced by cheaper cache lookups.
    request_rate: prompts per second.
    """
    num_prompts = request_rate * interval_seconds
    if num_prompts <= 0:
        return {"operational": 0, "embodied_ssd": 0, "embodied_other": 0, "total": 0}

    ic = interval_carbon(avg_power_watts, ci_gco2e_per_kwh,
                         cache_size_tb, hardware, interval_seconds)
    return {k: v / num_prompts for k, v in ic.items()}


def estimate_avg_power(
    base_power: float,
    ttft_no_cache: float,
    ttft_cached: float,
    rate: float,
    max_rate: float,
) -> float:
    """
    Estimate system average power for a cached configuration.

    In a continuous-batching server, prefill is the compute-intensive phase
    that dominates GPU utilization. The paper (Fig 3b) shows prefill is
    the majority of compute at moderate loads. Caching replaces expensive
    prefill computation with cheap cache lookups, meaningfully reducing
    the average power draw.

    The power reduction depends on:
    - How much TTFT drops (more savings → more compute avoided)
    - Load level (at higher load, more prefill overlaps → bigger effect)

    This is an approximation; real profiling (Part 2) gives exact values.
    """
    if ttft_no_cache <= 0:
        return base_power

    ttft_savings_frac = max(0, 1.0 - ttft_cached / ttft_no_cache)
    load_factor = min(1.0, rate / max_rate)

    # Calibrated against the paper's profiling data (Figure 11a):
    # At rate=1.5 with TTFT 1.73→0.65 (62% reduction), the effective
    # power drops by ~4%, yielding savings_ratio≈1.01 at ES (CI=124).
    # The coefficient (0.065) is fitted to this data point.
    power_reduction = ttft_savings_frac * load_factor * 0.065

    return base_power * (1.0 - power_reduction)


def carbon_ratio(cached_carbon: float, no_cache_carbon: float) -> float:
    """
    Paper's convention from Figure 8a: cached / no_cache.
    < 1 means caching reduces carbon (good).
    > 1 means caching increases carbon (bad).
    """
    if no_cache_carbon == 0:
        return float('inf')
    return cached_carbon / no_cache_carbon


def carbon_savings_ratio(cached_carbon: float, no_cache_carbon: float) -> float:
    """
    Paper's convention from Figure 11a heatmap: no_cache / cached.
    > 1 means caching saves carbon (good).
    < 1 means caching costs more (bad).
    """
    if cached_carbon == 0:
        return float('inf')
    return no_cache_carbon / cached_carbon


def sensitivity_sweep(
    base_power: float,
    power_cached: float,
    ci_gco2e_per_kwh: float,
    cache_size_tb: float,
    hardware: HardwareSpec,
    request_rate: float = 1.5,
    interval_seconds: float = 3600.0,
    ssd_embodied_range: list[float] = None,
    ssd_lifetime_range: list[float] = None,
) -> list[dict]:
    """Sweep SSD embodied carbon and lifetime values."""
    if ssd_embodied_range is None:
        ssd_embodied_range = [30.0, 60.0, 90.0]
    if ssd_lifetime_range is None:
        ssd_lifetime_range = [3.0, 5.0, 7.0]

    results = []
    for emb in ssd_embodied_range:
        for lt in ssd_lifetime_range:
            hw = HardwareSpec(
                gpu_embodied_kgco2e=hardware.gpu_embodied_kgco2e,
                gpu_count=hardware.gpu_count,
                cpu_embodied_kgco2e=hardware.cpu_embodied_kgco2e,
                mem_embodied_kgco2e=hardware.mem_embodied_kgco2e,
                ssd_embodied_kgco2e_per_tb=emb,
                lifetime_years=hardware.lifetime_years,
                ssd_lifetime_years=lt,
            )

            nc = per_prompt_carbon(base_power, ci_gco2e_per_kwh, 0.0,
                                   hw, request_rate, interval_seconds)
            ca = per_prompt_carbon(power_cached, ci_gco2e_per_kwh,
                                   cache_size_tb, hw, request_rate, interval_seconds)

            results.append({
                "ssd_kgco2e_per_tb": emb,
                "ssd_lifetime_years": lt,
                "carbon_no_cache": nc["total"],
                "carbon_cached": ca["total"],
                "ratio": carbon_ratio(ca["total"], nc["total"]),
                "savings_ratio": carbon_savings_ratio(ca["total"], nc["total"]),
            })
    return results
