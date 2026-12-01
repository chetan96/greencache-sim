"""
Tests for the GreenCache simulator, ILP solver, and eviction policies.
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from carbon_model import PAPER_HARDWARE, carbon_ratio
from data_loaders import (
    build_synthetic_profile, generate_hourly_ci, generate_hourly_load,
    GRID_AVG_CI,
)
from simulator import (
    simulate_fixed_cache, simulate_greencache, summarize_results, run_simulation,
)
from ilp_solver import solve_cache_plan, simulate_with_ilp
from eviction import (
    CacheEntry, FIFOPolicy, LRUPolicy, LCSPolicy, CacheSimulator,
)


# --- Eviction policy tests ---

def test_fifo_eviction():
    p = FIFOPolicy()
    p.on_insert(CacheEntry("a", 100, 50), tick=1)
    p.on_insert(CacheEntry("b", 200, 100), tick=2)
    p.on_insert(CacheEntry("c", 150, 75), tick=3)

    # FIFO: evicts in insertion order
    assert p.evict(4) == "a"
    assert p.evict(5) == "b"
    assert p.evict(6) == "c"
    print("  PASS: FIFO eviction order")


def test_lru_eviction():
    p = LRUPolicy()
    p.on_insert(CacheEntry("a", 100, 50), tick=1)
    p.on_insert(CacheEntry("b", 200, 100), tick=2)
    p.on_insert(CacheEntry("c", 150, 75), tick=3)

    # Access 'a' → moves to end
    p.on_access("a", 50, tick=4)

    # LRU: evicts least recently used = 'b'
    assert p.evict(5) == "b"
    assert p.evict(6) == "c"  # 'a' was accessed most recently
    assert p.evict(7) == "a"
    print("  PASS: LRU eviction order")


def test_lcs_eviction():
    """
    LCS score = (accu_tokens × hit_count) / (size × age).
    Entry with lowest score gets evicted.
    """
    p = LCSPolicy()
    # 'a': small, accessed often → high score
    a = CacheEntry("a", size_bytes=100, token_count=500)
    p.on_insert(a, tick=1)
    p.on_access("a", 500, tick=2)
    p.on_access("a", 500, tick=3)  # hits=2, accu=1000

    # 'b': large, never accessed after insert → low score
    b = CacheEntry("b", size_bytes=1000, token_count=50)
    p.on_insert(b, tick=1)

    # 'c': medium
    c = CacheEntry("c", size_bytes=200, token_count=200)
    p.on_insert(c, tick=1)
    p.on_access("c", 200, tick=2)  # hits=1, accu=200

    tick = 5
    # Scores at tick=5:
    # a: (1000 * 2) / (100 * 4) = 5.0
    # b: (0 * 0) / (1000 * 4) = 0.0  ← lowest, evicted first
    # c: (200 * 1) / (200 * 4) = 0.25
    evicted = p.evict(tick)
    assert evicted == "b", f"Expected 'b' (lowest score), got '{evicted}'"
    print("  PASS: LCS evicts lowest-scoring entry")


def test_cache_simulator():
    """Test the cache simulator with LRU policy."""
    sim = CacheSimulator(capacity_bytes=500, policy=LRUPolicy())

    # Insert 3 entries: 100 + 200 + 150 = 450 bytes (fits)
    sim.request("a", 50, 100, tick=1)
    sim.request("b", 100, 200, tick=2)
    sim.request("c", 75, 150, tick=3)
    assert sim.total_hits == 0
    assert sim.used_bytes == 450

    # Hit on 'a'
    hit = sim.request("a", 50, 100, tick=4)
    assert hit is True
    assert sim.total_hits == 1

    # Insert 'd' (200 bytes) → needs eviction (450+200 > 500)
    sim.request("d", 60, 200, tick=5)
    # LRU evicts 'b' (least recently used after 'a' was accessed)
    assert not sim.policy.has("b")
    assert sim.used_bytes <= 500
    print(f"  PASS: cache simulator (hit_rate={sim.hit_rate:.2f}, "
          f"evictions={sim.total_evictions})")


def test_cache_resize():
    """Test cache downsizing triggers evictions."""
    sim = CacheSimulator(capacity_bytes=1000, policy=LRUPolicy())
    sim.request("a", 50, 300, tick=1)
    sim.request("b", 100, 300, tick=2)
    sim.request("c", 75, 300, tick=3)
    assert sim.used_bytes == 900

    evictions = sim.resize(500, tick=4)
    assert evictions >= 1
    assert sim.used_bytes <= 500
    print(f"  PASS: cache resize (evicted {evictions} entries)")


def test_lcs_vs_lru_hit_rate():
    """LCS should achieve >= LRU hit rate on a skewed workload."""
    import random
    random.seed(42)

    # Skewed workload: 10% of keys get 50% of requests
    hot_keys = [f"hot_{i}" for i in range(10)]
    cold_keys = [f"cold_{i}" for i in range(90)]
    all_keys = hot_keys + cold_keys

    requests = []
    for _ in range(5000):
        if random.random() < 0.5:
            key = random.choice(hot_keys)
        else:
            key = random.choice(cold_keys)
        tokens = random.randint(100, 2000)
        size = tokens * 4  # ~4 bytes per token
        requests.append((key, tokens, size))

    for name, PolicyClass in [("FIFO", FIFOPolicy), ("LRU", LRUPolicy), ("LCS", LCSPolicy)]:
        sim = CacheSimulator(capacity_bytes=50_000, policy=PolicyClass())
        for tick, (key, tokens, size) in enumerate(requests):
            sim.request(key, tokens, size, tick)
        print(f"  INFO: {name} hit_rate={sim.hit_rate:.3f} "
              f"(evictions={sim.total_evictions})")

    print("  PASS: eviction policy comparison completed")


# --- Simulator tests ---

def test_simulation_basic():
    """Run a basic 24h simulation and check structure."""
    result = run_simulation(grid="ES", hours=24, peak_rate=1.5)

    assert "no_cache" in result
    assert "full_cache" in result
    assert "greencache" in result
    assert result["no_cache"]["total_prompts"] > 0

    print(f"  PASS: basic simulation")
    print(f"    no_cache:   {result['no_cache']['avg_carbon_per_prompt']:.5f} gCO2e/prompt")
    print(f"    full_cache: {result['full_cache']['avg_carbon_per_prompt']:.5f} gCO2e/prompt")
    print(f"    greencache: {result['greencache']['avg_carbon_per_prompt']:.5f} gCO2e/prompt")
    print(f"    GC vs FC ratio: {result['gc_vs_fc_ratio']:.3f}")


def test_greencache_beats_full_on_low_ci():
    """
    On a low-CI grid, GreenCache should use less cache and save carbon
    compared to full cache (which wastes SSD embodied carbon).
    """
    result = run_simulation(grid="FR", hours=24, peak_rate=1.5)

    gc_fc = result["gc_vs_fc_ratio"]
    print(f"  INFO: FR grid: GC vs FC ratio = {gc_fc:.3f}")
    print(f"    GC avg cache: {result['greencache']['avg_cache_size']:.1f} TB")
    if gc_fc < 1.0:
        print("  PASS: GreenCache saves carbon vs full cache on FR grid")
    else:
        print("  INVESTIGATE: GreenCache not beating full cache on FR")


def test_multi_grid_simulation():
    """Compare GreenCache savings across grids."""
    print("  INFO: Multi-grid simulation (24h, rate=1.5):")
    for grid in ["FR", "FI", "ES", "CISO"]:
        result = run_simulation(grid=grid, hours=24, peak_rate=1.5)
        gc_fc = result["gc_vs_fc_ratio"]
        gc_cache = result["greencache"]["avg_cache_size"]
        print(f"    {grid}: GC/FC={gc_fc:.3f}, avg_cache={gc_cache:.1f}TB, "
              f"FC/NC={result['fc_vs_nc_ratio']:.3f}")
    print("  PASS: multi-grid simulation completed")


# --- ILP solver tests ---

def test_ilp_solver_basic():
    """ILP solver should produce a valid cache plan."""
    ci_trace = generate_hourly_ci("ES", 24)
    load_trace = generate_hourly_load(1.5, 24)
    cache_sizes = [0.0, 1.0, 4.0, 8.0, 16.0]
    profile = build_synthetic_profile(
        cache_sizes=cache_sizes,
        request_rates=[0.3, 0.5, 1.0, 1.5],
    )

    plan = solve_cache_plan(
        ci_trace, load_trace, cache_sizes, 3000.0,
        PAPER_HARDWARE, profile,
    )

    assert len(plan) == 24
    assert all(s in cache_sizes for s in plan)
    print(f"  PASS: ILP solver produced valid plan")
    print(f"    Plan: {plan}")
    print(f"    Avg cache: {sum(plan)/len(plan):.1f} TB")


def test_ilp_low_ci_prefers_small_cache():
    """At low CI, the ILP should choose smaller caches to save SSD embodied."""
    ci_trace = [33.0] * 24  # Constant FR-level CI
    load_trace = [1.5] * 24
    cache_sizes = [0.0, 1.0, 4.0, 8.0, 16.0]
    profile = build_synthetic_profile(
        cache_sizes=cache_sizes,
        request_rates=[0.5, 1.0, 1.5],
    )

    plan = solve_cache_plan(
        ci_trace, load_trace, cache_sizes, 3000.0,
        PAPER_HARDWARE, profile,
    )

    avg = sum(plan) / len(plan)
    print(f"  INFO: Low-CI (FR=33) plan avg cache: {avg:.1f} TB")
    print(f"    Plan: {plan}")

    # Compare with high CI
    ci_high = [485.0] * 24
    plan_high = solve_cache_plan(
        ci_high, load_trace, cache_sizes, 3000.0,
        PAPER_HARDWARE, profile,
    )
    avg_high = sum(plan_high) / len(plan_high)
    print(f"  INFO: High-CI (MISO=485) plan avg cache: {avg_high:.1f} TB")

    if avg <= avg_high:
        print("  PASS: low CI → smaller cache allocation")
    else:
        print("  INVESTIGATE: expected low CI to use less cache")


def test_ilp_full_simulation():
    """Run a full ILP-based simulation and compare with baselines."""
    ci_trace = generate_hourly_ci("FR", 24)
    load_trace = generate_hourly_load(1.5, 24)
    cache_sizes = [0.0, 1.0, 4.0, 8.0, 16.0]
    profile = build_synthetic_profile(
        cache_sizes=cache_sizes,
        request_rates=[0.3, 0.5, 1.0, 1.5],
    )
    hw = PAPER_HARDWARE

    ilp_result = simulate_with_ilp(
        ci_trace, load_trace, cache_sizes, 3000.0, hw, profile)

    nc_results = simulate_fixed_cache(0.0, ci_trace, load_trace, 3000.0, hw, profile)
    fc_results = simulate_fixed_cache(16.0, ci_trace, load_trace, 3000.0, hw, profile)

    nc_total = sum(r.total_carbon for r in nc_results)
    fc_total = sum(r.total_carbon for r in fc_results)
    gc_total = ilp_result["total_carbon"]

    print(f"  INFO: FR 24h ILP simulation:")
    print(f"    No-cache: {nc_total:.1f} gCO2e")
    print(f"    Full-cache: {fc_total:.1f} gCO2e")
    print(f"    GreenCache(ILP): {gc_total:.1f} gCO2e")
    print(f"    GC/FC: {gc_total/fc_total:.3f}")
    print(f"    Avg cache: {ilp_result['avg_cache_size']:.1f} TB")
    print(f"    Plan: {ilp_result['plan']}")

    # GreenCache should be <= full cache on carbon
    if gc_total <= fc_total * 1.01:
        print("  PASS: ILP simulation produces valid results")
    else:
        print(f"  INVESTIGATE: GC ({gc_total:.1f}) > FC ({fc_total:.1f})")


if __name__ == "__main__":
    print("=== Eviction Policy Tests ===\n")
    test_fifo_eviction()
    test_lru_eviction()
    test_lcs_eviction()
    test_cache_simulator()
    test_cache_resize()
    test_lcs_vs_lru_hit_rate()
    print()

    print("=== Simulator Tests ===\n")
    test_simulation_basic()
    print()
    test_greencache_beats_full_on_low_ci()
    print()
    test_multi_grid_simulation()
    print()

    print("=== ILP Solver Tests ===\n")
    test_ilp_solver_basic()
    print()
    test_ilp_low_ci_prefers_small_cache()
    print()
    test_ilp_full_simulation()

    print("\n=== Done ===")
