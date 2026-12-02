"""Tests for the measured-profile fleet simulation (measured.py)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from carbon_model import CHPC_HARDWARE
from measured import MeasuredPoint, MeasuredProfile, fleet_hour, simulate_measured, summarize


def _pt(c, r, p90_ttft, gpu_w):
    return MeasuredPoint(c, r, p90_ttft / 2, p90_ttft, 0.01, 0.02, gpu_w, 200.0, 0.5 if c else 0.0)


# No cache meets the SLO up to 8 req/s, a 2 GB cache up to 16; power depends on rate only.
POINTS = [_pt(c, r, t, w) for c, rows in {
    0.0: [(4, 0.1, 280), (8, 0.2, 300), (16, 60.0, 310)],
    2.0: [(4, 0.1, 280), (8, 0.1, 300), (16, 0.3, 310)],
}.items() for r, t, w in rows]


def test_max_rate_and_power():
    p = MeasuredProfile(POINTS, cpu_share=0.0)
    assert p.max_rate(0.0) == 8 and p.max_rate(2.0) == 16
    assert p.power(2.0, 6) == 290          # interpolated between 4 and 8 req/s
    assert p.power(2.0, 1) == 280          # clamped below the lowest rate


def test_cache_halves_gpus_at_high_load():
    p = MeasuredProfile(POINTS, cpu_share=0.0)
    assert fleet_hour(p, 0.0, 32, 100, CHPC_HARDWARE).gpus == 4
    assert fleet_hour(p, 2.0, 32, 100, CHPC_HARDWARE).gpus == 2


def test_greencache_skips_cache_at_low_load():
    p = MeasuredProfile(POINTS, cpu_share=0.0)
    s = summarize(simulate_measured(p, [100, 100], [4, 30]))
    assert s["greencache"]["cache_gb_per_hour"] == [0.0, 2.0]
    assert s["gc_vs_none_pct"] < 0 and s["gc_vs_full_pct"] <= 0
