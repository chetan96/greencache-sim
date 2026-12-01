"""
Loaders for carbon intensity traces, load traces, and profile tables.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path


# Average CI values from the paper (Figure 2a), gCO2e/kWh
GRID_AVG_CI = {
    "FR": 33.0,
    "FI": 76.0,
    "ES": 124.0,
    "CISO": 231.0,
    # Additional grids from the paper's Figure 8a
    "SE": 10.0,
    "IS": 20.0,
    "BC": 50.0,
    "GB": 150.0,
    "DE": 200.0,
    "PJM": 350.0,
    "SOCO": 400.0,
    "MISO": 485.0,
}

# Hourly CI for CISO on July 6, 2022 (approximated from Figure 2b)
# The paper shows CI dropping to ~37 at 7 AM and peaking at ~232 at 8 PM
CISO_HOURLY_CI = [
    170, 155, 145, 140, 135, 120, 80, 37, 45, 55,
    65, 75, 85, 100, 130, 160, 190, 210, 230, 232,
    220, 200, 185, 175,
]

# Synthetic hourly CI profiles for other grids (scaled from CISO pattern)
def generate_hourly_ci(grid: str, hours: int = 24) -> list[float]:
    """
    Generate hourly CI trace for a grid.
    Uses CISO pattern scaled to the grid's average CI.
    """
    if grid == "CISO":
        base = CISO_HOURLY_CI
    else:
        avg = GRID_AVG_CI.get(grid, 124.0)
        ciso_avg = sum(CISO_HOURLY_CI) / len(CISO_HOURLY_CI)
        scale = avg / ciso_avg
        base = [ci * scale for ci in CISO_HOURLY_CI]

    # Tile if more than 24 hours needed
    result = []
    for h in range(hours):
        result.append(base[h % 24])
    return result


# Azure trace-based request rate pattern (normalized, from paper Section 6.1)
# Approximated: peaks mid-day, low at night
AZURE_NORMALIZED_RATE = [
    0.3, 0.25, 0.2, 0.18, 0.15, 0.2, 0.35, 0.55,
    0.75, 0.9, 0.95, 1.0, 0.95, 0.9, 0.85, 0.8,
    0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.35,
]


def generate_hourly_load(peak_rate: float, hours: int = 24) -> list[float]:
    """
    Generate hourly request rate trace scaled to a peak rate.
    """
    result = []
    for h in range(hours):
        result.append(AZURE_NORMALIZED_RATE[h % 24] * peak_rate)
    return result


@dataclass
class ProfileEntry:
    """One cell of the profiling heatmap (Figure 11)."""
    cache_size_tb: float
    request_rate: float
    avg_ttft: float        # seconds
    avg_tpot: float        # seconds
    avg_power_w: float     # watts (total server)
    hit_rate: float        # 0-1


def build_synthetic_profile(
    cache_sizes: list[float],
    request_rates: list[float],
    base_ttft: float = 1.7,
    base_tpot: float = 0.07,
    base_power: float = 1200.0,
    max_hit_rate: float = 0.71,
) -> list[ProfileEntry]:
    """
    Build a synthetic profile table that mimics the paper's trends.
    Used for testing the simulator before real profiling data is available.

    Trends from the paper:
    - Larger cache → lower TTFT (more hits), slightly lower TPOT
    - Higher request rate → higher TTFT/TPOT (more queuing)
    - Larger cache → higher hit rate (saturating)
    """
    max_cache = max(cache_sizes) if cache_sizes else 16.0
    max_rate = max(request_rates) if request_rates else 1.5

    entries = []
    for cs in cache_sizes:
        for rr in request_rates:
            # Hit rate: logarithmic growth with cache size
            if cs == 0:
                hr = 0.0
            else:
                import math
                hr = max_hit_rate * (math.log(1 + cs) / math.log(1 + max_cache))

            # TTFT: reduced by cache hits, increased by load
            rate_factor = 1.0 + 1.5 * (rr / max_rate) ** 2
            cache_factor = 1.0 - 0.6 * hr
            ttft = base_ttft * cache_factor * rate_factor

            # TPOT: slightly reduced by cache (less queuing), increased by load
            tpot = base_tpot * (1.0 - 0.15 * hr) * rate_factor

            # Power: slightly increases with load
            power = base_power * (0.85 + 0.15 * (rr / max_rate))

            entries.append(ProfileEntry(
                cache_size_tb=cs,
                request_rate=rr,
                avg_ttft=round(ttft, 3),
                avg_tpot=round(tpot, 3),
                avg_power_w=round(power, 1),
                hit_rate=round(hr, 3),
            ))
    return entries


def lookup_profile(
    profile: list[ProfileEntry],
    cache_size: float,
    request_rate: float,
) -> ProfileEntry:
    """Find the closest matching profile entry."""
    best = None
    best_dist = float('inf')
    for e in profile:
        dist = abs(e.cache_size_tb - cache_size) + abs(e.request_rate - request_rate)
        if dist < best_dist:
            best_dist = dist
            best = e
    return best


def load_profile_csv(path: str) -> list[ProfileEntry]:
    """Load profile table from a CSV produced by the profiling harness."""
    entries = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append(ProfileEntry(
                cache_size_tb=float(row["cache_size_tb"]),
                request_rate=float(row["request_rate"]),
                avg_ttft=float(row["avg_ttft"]),
                avg_tpot=float(row["avg_tpot"]),
                avg_power_w=float(row["avg_power_w"]),
                hit_rate=float(row["hit_rate"]),
            ))
    return entries


def save_profile_csv(profile: list[ProfileEntry], path: str):
    """Save profile table to CSV."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "cache_size_tb", "request_rate", "avg_ttft",
            "avg_tpot", "avg_power_w", "hit_rate",
        ])
        writer.writeheader()
        for e in profile:
            writer.writerow({
                "cache_size_tb": e.cache_size_tb,
                "request_rate": e.request_rate,
                "avg_ttft": e.avg_ttft,
                "avg_tpot": e.avg_tpot,
                "avg_power_w": e.avg_power_w,
                "hit_rate": e.hit_rate,
            })
