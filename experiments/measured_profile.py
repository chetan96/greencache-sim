"""
Carbon results from a CHPC-measured profile (see measured.py).

    python experiments/measured_profile.py results/profile_tinyllama_gpuprefix.csv
    python experiments/measured_profile.py results/profile_llama8b_disk.csv --peak 4

Writes <csv stem>_carbon.json next to the CSV.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measured import MeasuredProfile, load_measured_profile, run_measured  # noqa: E402

GRIDS = ["FR", "FI", "ES", "CISO", "MISO"]

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--peak", type=float, default=32.0, help="fleet peak load, req/s")
ap.add_argument("--ttft-slo", type=float, default=2.5)
ap.add_argument("--tpot-slo", type=float, default=0.2)
ap.add_argument("--cpu-share", type=float, default=8 / 64)
a = ap.parse_args()
kw = dict(ttft_slo=a.ttft_slo, tpot_slo=a.tpot_slo, cpu_share=a.cpu_share)

prof = MeasuredProfile(load_measured_profile(a.csv), **kw)
print(f"SLO: p90 TTFT <= {a.ttft_slo}s, p90 TPOT <= {a.tpot_slo}s;"
      f" CPU share {prof.cpu_w:.0f} W per GPU")
print("cache GB  max rate in SLO  hit rate")
for c in prof.cache_sizes:
    hr = sum(p.hit_rate for p in prof.by_cache[c]) / len(prof.by_cache[c])
    print(f"{c:7g}  {prof.max_rate(c):15g}  {hr:8.2f}")

out = {"csv": a.csv, "peak_rate": a.peak, **kw, "grids": {}}
print(f"\n24 h fleet simulation, peak {a.peak:g} req/s (change in g/prompt)")
print("grid   full vs none  GC vs none  GC vs full  GPU-h none/full/GC  GC cache sizes")
for g in GRIDS:
    s = run_measured(a.csv, grid=g, peak_rate=a.peak, **kw)
    nc, fc, gc = s["no_cache"], s["full_cache"], s["greencache"]
    saved = (nc["operational_g"] + nc["embodied_other_g"]
             - fc["operational_g"] - fc["embodied_other_g"])
    s["cache_embodied_share_of_savings"] = fc["embodied_cache_g"] / saved if saved > 0 else None
    out["grids"][g] = s
    print(f"{g:5s} {s['full_vs_none_pct']:+12.1f}% {s['gc_vs_none_pct']:+10.1f}% "
          f"{s['gc_vs_full_pct']:+10.2f}%  {nc['gpu_hours']:4d}/{fc['gpu_hours']}/{gc['gpu_hours']}"
          f"            {sorted(set(gc['cache_gb_per_hour']))}")

dst = Path(a.csv).with_name(Path(a.csv).stem + "_carbon.json")
dst.write_text(json.dumps(out, indent=1))
print("\nwrote", dst)
