# GreenCache Reproduction — Progress Log

## Status: Parts 1 & 3 complete (local). Part 2 harness written + tested locally with mock server (2026-11-29); CHPC runs pending.

---

## Paper Quick Reference
**"Cache Your Prompt When It's Green"** — SIGMETRICS 2026

**Core idea:** KV-cache for LLM serving saves prefill computation (reduces operational carbon) but SSDs that store it add embodied carbon. Whether caching helps depends on:
- **Carbon intensity (CI)** of the electricity grid (gCO2e/kWh)
- **Request rate** — more requests = more savings from cached prefill

GreenCache dynamically resizes the cache each hour:
- **ILP solver (Eq 6):** minimize total carbon subject to 90% SLO attainment for TTFT and TPOT
- **LCS eviction (Eq 7):** Score = #Token × #Hit / (Size × Age) — evict lowest score
- **Carbon model (Eqs 1-5):** Total = Operational + Embodied. Operational = energy × CI. Embodied = (T/Lifetime) × hardware_embodied_carbon

**Key paper findings:**
- Low CI grids (FR=33): caching HURTS (+16.5% carbon) — SSD embodied > operational savings
- High CI grids (MISO=485): caching HELPS (-7.5% carbon) — operational savings > SSD embodied
- GreenCache adapts: uses small/no cache when CI is low, large cache when CI is high
- Crossover CI: ~50-80 gCO2e/kWh (depends on rate, hardware)

---

## Code Structure: `greencache_sim/`

### Part 1: Carbon Model + Data Pipeline

**`carbon_model.py`** — The carbon accounting engine
- `HardwareSpec` dataclass: GPU/CPU/memory/SSD embodied carbon + lifetime
- `PAPER_HARDWARE`: 4×L40 (106.4 kg), CPU (9.3), Mem (30.8), SSD (30 kg/TB, up to 16TB)
- `per_prompt_carbon(avg_power, ci, cache_size, hardware, rate)` → gCO2e breakdown per prompt
  - Interval-based: (avg_power × 3600 × CI/1000 + embodied) / (rate × 3600)
- `estimate_avg_power(base, ttft_nc, ttft_cached, rate, max_rate)` → watts
  - Coefficient 0.065 calibrated to paper's Fig 11a
- `sensitivity_sweep()` → sweeps SSD embodied (30-90 kg/TB) and lifetime (3-7 yr)

**`data_loaders.py`** — CI traces, load patterns, profile tables
- `GRID_AVG_CI`: 12 grids (FR=33, FI=70, ES=124, CISO=200, ..., MISO=485)
- `generate_hourly_ci(grid, hours)` → 24h CI trace with realistic variation
- `generate_hourly_load(peak_rate, hours)` → Azure-like diurnal pattern
- `build_synthetic_profile()` → ProfileEntry table (cache_size × rate → TTFT, TPOT, power, hit_rate)
- `load_profile_csv()` / `save_profile_csv()` → for real CHPC profiling data

### Part 3: Simulator + ILP + Eviction

**`simulator.py`** — Trace-driven 24h simulation
- `simulate_fixed_cache(size, ci_trace, load_trace, ...)` → no-cache or full-cache baseline
- `simulate_greencache(...)` → greedy per-hour cache sizing (pick lowest-carbon option meeting SLO)
- `run_simulation(grid, hours, peak_rate, ...)` → one-call entry point, returns summary dict

**`ilp_solver.py`** — PuLP/CBC optimization (Eq 6)
- `solve_cache_plan(ci_trace, load_trace, cache_sizes, ...)` → list of cache sizes per hour
- `simulate_with_ilp(...)` → full end-to-end ILP simulation with per-hour results

**`eviction.py`** — Cache eviction policies + simulator
- `FIFOPolicy`, `LRUPolicy`, `LCSPolicy` — all implement the same Protocol
- `LCSPolicy._score()`: (accu_tokens × hit_count) / (size × age) — Eq 7
- `CacheSimulator`: manages capacity, processes requests, tracks hits/misses/evictions
- `CacheSimulator.resize(new_capacity, tick)` → evict until fits

### Part 2: Profiling Harness (`profiling/`, `chpc/`)

- `profiling/workload.py` — Doc-QA workload: Zipf-popular docs (shared prefix) + unique question; deterministic per seed; `LRUHitEstimator` client-side hit-rate fallback
- `profiling/loadgen.py` — Poisson open-loop client, streaming `/v1/completions`, per-request TTFT/TPOT
- `profiling/power_monitor.py` — GPU via NVML/nvidia-smi, CPU via RAPL (else `--cpu-power-w` estimate), `--static-power-w`
- `profiling/server.py` — launches vLLM per cache size. Backends: `vllm-lmcache` (disk or cpu tier), `vllm-prefix` (fallback), `mock`. Hit rate from LMCache log lines → /metrics → LRU estimate
- `profiling/profile_sweep.py` — main sweep; CSV compatible with `load_profile_csv()` (+ p90s, power breakdown, sources); `--resume`
- `profiling/mock_server.py` — fake server for laptop testing
- `chpc/setup_env.sh`, `chpc/smoke_tinyllama.slurm`, `chpc/profile_llama8b.slurm`
- `tests/test_profiling.py` — 7 tests incl. end-to-end mock sweep

Note: cache sizes are in GB for the 8B model (CSV `cache_size_tb` = GB/1000). The carbon model's SSD embodied term will be small at this scale — scaling to paper's TB range is a Part 4 question.

### Tests (all passing)

**`tests/test_carbon_model.py`** — 11 tests
- Paper's embodied fractions validated (76.6% SSD)
- FR caching hurts (+8.4%), MISO caching helps (-1.7%)
- Crossover CI ≈ 151, rate effect, sensitivity sweep

**`tests/test_simulator.py`** — 10 tests
- Eviction ordering (FIFO, LRU, LCS)
- LCS hit rate 0.52 > LRU 0.30 > FIFO 0.27
- 24h multi-grid simulation
- ILP produces valid adaptive cache plans

---

## Key Results (with synthetic profile)

| Grid | CI  | FC/NC  | GC/FC  | GC avg cache |
|------|-----|--------|--------|-------------|
| FR   | 33  | 1.098  | 0.927  | 3.3 TB      |
| FI   | 70  | 1.038  | 0.969  | 3.3 TB      |
| ES   | 124 | 1.020  | 0.982  | 3.5 TB      |
| CISO | 200 | 1.017  | 0.985  | 3.7 TB      |

FC/NC > 1 means full cache hurts vs no cache. GC/FC < 1 means GreenCache improves on full cache.

---

## What's Next

### Part 2: CHPC runs
- [x] Harness written, tested with mock server
- [ ] `bash chpc/setup_env.sh` on CHPC; smoke test with TinyLlama
- [ ] Full Llama-3.1-8B sweep (disk tier); optional cpu tier for Part 4
- [ ] Copy `results/*.csv` back; wire `load_profile_csv()` into `run_simulation`
- Measure real TTFT, TPOT, power for different (cache_size, request_rate) combos
- Save as CSV → plug into `data_loaders.load_profile_csv()`

### Part 4: Model-Size Extension + Final Analysis
- "Prefill-FLOPs-saved-per-GB" metric (professor's feedback)
- Sensitivity analysis with real profiling data
- DRAM vs SSD discussion
- Final plots reproducing paper's Fig 8a, 11a

---

## Dependencies
- Python 3.9+
- PuLP (for ILP solver): `pip install pulp`
- No GPU needed for Parts 1, 3, 4

## Running Tests
```bash
cd greencache_sim
python3 -I tests/test_carbon_model.py
python3 -I tests/test_simulator.py
python3 -I tests/test_profiling.py   # ~40 s, uses mock server
```
