"""
ILP solver for GreenCache cache sizing decisions.
Implements the optimization from Equation 6 of the paper.

Given predicted CI and load for the next N hours, finds the cache size
at each hour that minimizes total carbon while meeting SLO constraints.
"""

import pulp

from carbon_model import (
    HardwareSpec, PAPER_HARDWARE, per_prompt_carbon,
    estimate_avg_power, lifetime_seconds,
)
from data_loaders import ProfileEntry, lookup_profile


def solve_cache_plan(
    ci_trace: list[float],
    load_trace: list[float],
    cache_size_options: list[float],
    base_power: float,
    hardware: HardwareSpec,
    profile: list[ProfileEntry],
    ttft_slo: float = 2.5,
    tpot_slo: float = 0.2,
    slo_target: float = 0.9,
    max_rate: float = 2.5,
    time_limit_seconds: int = 30,
) -> list[float]:
    """
    Solve the ILP from Equation 6 to find optimal cache size per hour.

    Returns list of cache sizes, one per hour.
    """
    T = len(ci_trace)
    S = cache_size_options

    prob = pulp.LpProblem("GreenCache", pulp.LpMinimize)

    # Decision variables: x[t][s] = 1 if cache size s is chosen at hour t
    x = {}
    for t in range(T):
        for s_idx, s in enumerate(S):
            x[t, s_idx] = pulp.LpVariable(f"x_{t}_{s_idx}", cat="Binary")

    # Constraint: exactly one cache size per hour
    for t in range(T):
        prob += pulp.lpSum(x[t, s_idx] for s_idx in range(len(S))) == 1

    # Precompute carbon and SLO data for each (hour, cache_size) combo
    carbon_data = {}  # (t, s_idx) → per-prompt carbon
    slo_met = {}      # (t, s_idx) → fraction of prompts meeting SLO

    for t in range(T):
        ci = ci_trace[t]
        rate = load_trace[t]
        if rate <= 0:
            for s_idx in range(len(S)):
                carbon_data[t, s_idx] = 0.0
                slo_met[t, s_idx] = 1.0
            continue

        entry_nc = lookup_profile(profile, 0.0, rate)
        for s_idx, s in enumerate(S):
            entry = lookup_profile(profile, s, rate)
            avg_power = estimate_avg_power(
                base_power, entry_nc.avg_ttft, entry.avg_ttft, rate, max_rate)
            pp = per_prompt_carbon(avg_power, ci, s, hardware, rate)
            num_prompts = rate * 3600
            carbon_data[t, s_idx] = pp["total"] * num_prompts

            # SLO: check if TTFT and TPOT meet thresholds
            ttft_ok = 1.0 if entry.avg_ttft <= ttft_slo else 0.0
            tpot_ok = 1.0 if entry.avg_tpot <= tpot_slo else 0.0
            slo_met[t, s_idx] = min(ttft_ok, tpot_ok)

    # Objective: minimize total carbon
    prob += pulp.lpSum(
        carbon_data[t, s_idx] * x[t, s_idx]
        for t in range(T) for s_idx in range(len(S))
    )

    # SLO constraint: at least slo_target fraction of hours must meet SLO
    total_prompts = sum(max(0, r) * 3600 for r in load_trace)
    if total_prompts > 0:
        prob += pulp.lpSum(
            slo_met[t, s_idx] * x[t, s_idx] * max(0, load_trace[t]) * 3600
            for t in range(T) for s_idx in range(len(S))
        ) >= slo_target * total_prompts

    # Solve
    solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit_seconds)
    prob.solve(solver)

    if prob.status != pulp.constants.LpStatusOptimal:
        # Fallback: return largest cache (best SLO) for all hours
        return [max(S)] * T

    # Extract solution
    result = []
    for t in range(T):
        chosen = max(S)
        for s_idx, s in enumerate(S):
            if pulp.value(x[t, s_idx]) is not None and pulp.value(x[t, s_idx]) > 0.5:
                chosen = s
                break
        result.append(chosen)

    return result


def simulate_with_ilp(
    ci_trace: list[float],
    load_trace: list[float],
    cache_size_options: list[float],
    base_power: float,
    hardware: HardwareSpec,
    profile: list[ProfileEntry],
    ttft_slo: float = 2.5,
    tpot_slo: float = 0.2,
    slo_target: float = 0.9,
    max_rate: float = 2.5,
) -> dict:
    """
    Run the full ILP-based simulation.
    Returns per-hour results and summary.
    """
    plan = solve_cache_plan(
        ci_trace, load_trace, cache_size_options, base_power,
        hardware, profile, ttft_slo, tpot_slo, slo_target, max_rate)

    hours = []
    for t, (ci, rate, cs) in enumerate(zip(ci_trace, load_trace, plan)):
        if rate <= 0:
            continue
        entry_nc = lookup_profile(profile, 0.0, rate)
        entry = lookup_profile(profile, cs, rate)
        avg_power = estimate_avg_power(
            base_power, entry_nc.avg_ttft, entry.avg_ttft, rate, max_rate)
        pp = per_prompt_carbon(avg_power, ci, cs, hardware, rate)
        num_prompts = int(rate * 3600)
        hours.append({
            "hour": t,
            "ci": ci,
            "rate": rate,
            "cache_size": cs,
            "carbon_per_prompt": pp["total"],
            "total_carbon": pp["total"] * num_prompts,
            "num_prompts": num_prompts,
            "ttft": entry.avg_ttft,
            "tpot": entry.avg_tpot,
        })

    total_carbon = sum(h["total_carbon"] for h in hours)
    total_prompts = sum(h["num_prompts"] for h in hours)
    return {
        "plan": plan,
        "hours": hours,
        "total_carbon": total_carbon,
        "total_prompts": total_prompts,
        "avg_carbon_per_prompt": total_carbon / total_prompts if total_prompts else 0,
        "avg_cache_size": sum(plan) / len(plan) if plan else 0,
    }
