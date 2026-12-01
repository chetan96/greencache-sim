# GreenCache Reproduction — Implementation Plan

## Part 1: Data Pipeline + Carbon Model (Pure Python, local)
- Carbon emission equations (Eqs 1-5) as reusable module
- Sensitivity framework: SSD embodied carbon (30-90 kgCO2e/TB), lifetime (3-7 yr)
- CI trace loader (CarbonCast), load trace loader (Azure), dataset prep
- Utah grid (PACE) alongside FR/FI/ES/CISO
- **Test:** reproduce paper's per-prompt carbon numbers

## Part 2: Profiling Harness (local test + CHPC run)
- vLLM + LMCache (or prefix caching fallback) benchmarking script
- Sweep cache sizes × request rates → profile table (TTFT, TPOT, power, hit rate)
- Local: TinyLlama-1.1B validation; CHPC: Llama-3.1-8B real measurements

## Part 3: ILP Solver + GreenCache Simulator + LCS Policy (Pure Python, local)
- ILP formulation (Eq 6) via PuLP/CBC
- Trace-driven simulator: profile table + CI trace + load trace → hourly cache decisions
- LCS eviction policy (Eqs 7-9), compare with LRU/FIFO
- 24h simulation: no-cache vs full-cache vs GreenCache
- **Test:** carbon savings plots comparable to paper's Figure 12

## Part 4: Model-Size Extension + Sensitivity + Final Analysis
- "prefill-FLOPs-saved-per-GB-of-cache" metric (professor feedback)
- Profile second model (Qwen2.5-3B or 1.5B) if feasible
- SSD embodied carbon + lifetime sensitivity sweep
- Cross-over CI analysis per model size
- DRAM vs SSD tradeoff discussion if using CPU offload

## Execution Order
Today: Part 1 → test → fix → Part 3 → test → fix
Later: Part 2 (CHPC), Part 4 (analysis)
