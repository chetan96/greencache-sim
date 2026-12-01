"""
GreenCache trace-driven simulator.

Takes a profile table, CI trace, and load trace, and simulates
hourly cache resizing decisions using an ILP solver.
Compares GreenCache vs full-cache vs no-cache.
"""

from dataclasses import dataclass

from carbon_model import (
    HardwareSpec, PAPER_HARDWARE, per_prompt_carbon,
    estimate_avg_power, carbon_ratio,
)
from data_loaders import (
    ProfileEntry, build_synthetic_profile, lookup_profile,
    generate_hourly_ci, generate_hourly_load,
)


@dataclass
class HourResult:
    """Carbon result for one hour of serving."""
    hour: int
    ci: float
    request_rate: float
    cache_size: float
    num_prompts: int
    carbon_per_prompt: float
    total_carbon: float
    operational: float
    embodied_ssd: float
    embodied_other: float


def simulate_fixed_cache(
    cache_size: float,
    ci_trace: list[float],
    load_trace: list[float],
    base_power: float,
    hardware: HardwareSpec,
    profile: list[ProfileEntry],
    max_rate: float = 2.5,
) -> list[HourResult]:
    """Simulate a fixed cache size (no-cache=0, full-cache=max)."""
    results = []
    for h, (ci, rate) in enumerate(zip(ci_trace, load_trace)):
        if rate <= 0:
            continue

        # Look up profiled TTFT for this cache/rate combo
        entry = lookup_profile(profile, cache_size, rate)
        # Estimate power for this configuration
        entry_no_cache = lookup_profile(profile, 0.0, rate)
        avg_power = estimate_avg_power(
            base_power, entry_no_cache.avg_ttft, entry.avg_ttft, rate, max_rate)

        pp = per_prompt_carbon(avg_power, ci, cache_size, hardware, rate)
        num_prompts = int(rate * 3600)
        results.append(HourResult(
            hour=h, ci=ci, request_rate=rate,
            cache_size=cache_size,
            num_prompts=num_prompts,
            carbon_per_prompt=pp["total"],
            total_carbon=pp["total"] * num_prompts,
            operational=pp["operational"] * num_prompts,
            embodied_ssd=pp["embodied_ssd"] * num_prompts,
            embodied_other=pp["embodied_other"] * num_prompts,
        ))
    return results


def simulate_greencache(
    ci_trace: list[float],
    load_trace: list[float],
    cache_sizes: list[float],
    base_power: float,
    hardware: HardwareSpec,
    profile: list[ProfileEntry],
    ttft_slo: float = 2.5,
    tpot_slo: float = 0.2,
    slo_target: float = 0.9,
    max_rate: float = 2.5,
) -> list[HourResult]:
    """
    Simulate GreenCache: pick the cache size each hour that minimizes
    carbon while meeting SLO constraints.

    Uses a greedy approach (pick best cache size per hour) rather than
    full ILP across all hours, since we use actual CI traces not forecasts.
    The ILP solver handles the multi-hour optimization in solve_ilp().
    """
    results = []
    for h, (ci, rate) in enumerate(zip(ci_trace, load_trace)):
        if rate <= 0:
            continue

        best_size = 0.0
        best_carbon = float('inf')

        for cs in cache_sizes:
            entry = lookup_profile(profile, cs, rate)

            # Check SLO: TTFT and TPOT must be within thresholds
            if entry.avg_ttft > ttft_slo or entry.avg_tpot > tpot_slo:
                continue

            entry_nc = lookup_profile(profile, 0.0, rate)
            avg_power = estimate_avg_power(
                base_power, entry_nc.avg_ttft, entry.avg_ttft, rate, max_rate)

            pp = per_prompt_carbon(avg_power, ci, cs, hardware, rate)
            if pp["total"] < best_carbon:
                best_carbon = pp["total"]
                best_size = cs

        # If no cache size meets SLO, use the largest (best latency)
        if best_carbon == float('inf'):
            best_size = max(cache_sizes)
            entry = lookup_profile(profile, best_size, rate)
            entry_nc = lookup_profile(profile, 0.0, rate)
            avg_power = estimate_avg_power(
                base_power, entry_nc.avg_ttft, entry.avg_ttft, rate, max_rate)
            pp = per_prompt_carbon(avg_power, ci, best_size, hardware, rate)
            best_carbon = pp["total"]

        pp = per_prompt_carbon(
            estimate_avg_power(
                base_power,
                lookup_profile(profile, 0.0, rate).avg_ttft,
                lookup_profile(profile, best_size, rate).avg_ttft,
                rate, max_rate),
            ci, best_size, hardware, rate)

        num_prompts = int(rate * 3600)
        results.append(HourResult(
            hour=h, ci=ci, request_rate=rate,
            cache_size=best_size,
            num_prompts=num_prompts,
            carbon_per_prompt=pp["total"],
            total_carbon=pp["total"] * num_prompts,
            operational=pp["operational"] * num_prompts,
            embodied_ssd=pp["embodied_ssd"] * num_prompts,
            embodied_other=pp["embodied_other"] * num_prompts,
        ))
    return results


def summarize_results(
    no_cache: list[HourResult],
    full_cache: list[HourResult],
    greencache: list[HourResult],
) -> dict:
    """Summarize 24h simulation results."""
    def agg(results):
        total_c = sum(r.total_carbon for r in results)
        total_p = sum(r.num_prompts for r in results)
        avg_cpp = total_c / total_p if total_p > 0 else 0
        cache_sizes = [r.cache_size for r in results]
        return {
            "total_carbon_gco2e": total_c,
            "total_prompts": total_p,
            "avg_carbon_per_prompt": avg_cpp,
            "avg_cache_size": sum(cache_sizes) / len(cache_sizes) if cache_sizes else 0,
            "min_cache_size": min(cache_sizes) if cache_sizes else 0,
            "max_cache_size": max(cache_sizes) if cache_sizes else 0,
        }

    nc = agg(no_cache)
    fc = agg(full_cache)
    gc = agg(greencache)

    return {
        "no_cache": nc,
        "full_cache": fc,
        "greencache": gc,
        "gc_vs_fc_ratio": carbon_ratio(gc["total_carbon_gco2e"],
                                        fc["total_carbon_gco2e"]),
        "gc_vs_nc_ratio": carbon_ratio(gc["total_carbon_gco2e"],
                                        nc["total_carbon_gco2e"]),
        "fc_vs_nc_ratio": carbon_ratio(fc["total_carbon_gco2e"],
                                        nc["total_carbon_gco2e"]),
    }


def run_simulation(
    grid: str = "ES",
    hours: int = 24,
    peak_rate: float = 1.5,
    max_cache_tb: float = 16.0,
    base_power: float = 3000.0,
    hardware: HardwareSpec = None,
    ttft_slo: float = 2.5,
    tpot_slo: float = 0.2,
) -> dict:
    """Run a full simulation for one grid."""
    if hardware is None:
        hardware = PAPER_HARDWARE

    ci_trace = generate_hourly_ci(grid, hours)
    load_trace = generate_hourly_load(peak_rate, hours)

    cache_sizes = [0.0] + [float(i) for i in range(1, int(max_cache_tb) + 1)]

    profile = build_synthetic_profile(
        cache_sizes=cache_sizes,
        request_rates=[r for r in [0.1, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]
                       if r <= peak_rate * 1.2],
    )

    no_cache = simulate_fixed_cache(
        0.0, ci_trace, load_trace, base_power, hardware, profile)
    full_cache = simulate_fixed_cache(
        max_cache_tb, ci_trace, load_trace, base_power, hardware, profile)
    greencache = simulate_greencache(
        ci_trace, load_trace, cache_sizes, base_power, hardware, profile,
        ttft_slo, tpot_slo)

    return summarize_results(no_cache, full_cache, greencache)
