"""
Part 2: profiling sweep over (cache size x request rate).

For each cache size: start a fresh server with that KV-cache budget, warm the
cache up, then run each request rate for --duration seconds while sampling
power. Every (cache size, rate) point appends one row to --out, in the format
read by data_loaders.load_profile_csv() (plus extra diagnostic columns).

Example (laptop, mock backend):
    python3 profiling/profile_sweep.py --backend mock --cache-sizes-gb 0,20,80 \
        --rates 1,2 --duration 10 --warmup 5 --out results/mock_profile.csv

Example (CHPC, see chpc/profile_llama8b.slurm):
    python profiling/profile_sweep.py --backend vllm-lmcache \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --cache-sizes-gb 0,10,25,50,100,200 --rates 0.25,0.5,1,1.5,2 \
        --cache-dir /scratch/local/$USER/$SLURM_JOB_ID/lmcache --resume
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from loadgen import run_load                                  # noqa: E402
from power_monitor import PowerMonitor                        # noqa: E402
from server import (ManagedServer, ServerConfig,              # noqa: E402
                    hit_rate_from_metrics, kv_bytes_per_token_from_model,
                    parse_lmcache_hits)
from workload import DocQAWorkload, LRUHitEstimator           # noqa: E402

# First six columns = data_loaders.ProfileEntry / load_profile_csv()
FIELDS = [
    "cache_size_tb", "request_rate", "avg_ttft", "avg_tpot", "avg_power_w", "hit_rate",
    "cache_size_gb", "achieved_rate", "num_ok", "num_err",
    "p50_ttft", "p90_ttft", "p99_ttft", "p50_tpot", "p90_tpot", "p99_tpot",
    "gpu_power_w", "cpu_power_w", "static_power_w", "energy_per_req_j",
    "power_source", "hit_rate_source", "hit_rate_lru_est",
    "avg_prompt_tokens", "avg_output_tokens",
    "backend", "model", "lmcache_tier", "duration_s", "timestamp",
]


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _done_points(path: Path) -> set[tuple[float, float]]:
    if not path.exists():
        return set()
    with open(path) as f:
        return {(float(r["cache_size_gb"]), float(r["request_rate"]))
                for r in csv.DictReader(f)}


def _append_row(path: Path, row: dict):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def _load_tokenizer(model: str, backend: str):
    if backend == "mock":
        return None
    try:
        from transformers import AutoTokenizer  # type: ignore
        return AutoTokenizer.from_pretrained(model)
    except Exception as e:
        print(f"[warn] could not load tokenizer ({e}); prompt lengths will be approximate")
        return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("server")
    g.add_argument("--backend", default="vllm-lmcache",
                   choices=["vllm-lmcache", "vllm-prefix", "mock"])
    g.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    g.add_argument("--port", type=int, default=8000)
    g.add_argument("--cache-dir", default="/tmp/lmcache",
                   help="where LMCache's disk tier writes KV (use node-local SSD)")
    g.add_argument("--lmcache-tier", default="disk", choices=["disk", "cpu"],
                   help="disk = SSD cache like the paper; cpu = DRAM cache (Part 4)")
    g.add_argument("--cpu-buffer-gb", type=float, default=2.0)
    g.add_argument("--chunk-size", type=int, default=256)
    g.add_argument("--gpu-mem-util", type=float, default=0.90)
    g.add_argument("--max-model-len", type=int, default=8192)
    g.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    g.add_argument("--gpu-prefix-caching", action="store_true",
                   help="also keep vLLM's GPU prefix cache on (off isolates LMCache)")
    g.add_argument("--kv-bytes-per-token", type=float, default=None,
                   help="override; default computed from the model config")
    g.add_argument("--server-timeout", type=float, default=1200.0)
    g.add_argument("--server-arg", action="append", default=[],
                   help="extra arg passed to the server (repeatable)")

    g = p.add_argument_group("sweep")
    g.add_argument("--cache-sizes-gb", default="0,10,25,50,100")
    g.add_argument("--rates", default="0.5,1,1.5,2", help="request rates, req/s")
    g.add_argument("--duration", type=float, default=300.0, help="seconds per rate")
    g.add_argument("--warmup", type=float, default=180.0,
                   help="seconds of warm-up traffic per cache size (not recorded)")
    g.add_argument("--warmup-rate", type=float, default=None,
                   help="default: the median of --rates")
    g.add_argument("--drain-timeout", type=float, default=300.0)
    g.add_argument("--request-timeout", type=float, default=600.0)

    g = p.add_argument_group("workload")
    g.add_argument("--num-docs", type=int, default=400)
    g.add_argument("--doc-tokens-min", type=int, default=2000)
    g.add_argument("--doc-tokens-max", type=int, default=6000)
    g.add_argument("--question-tokens", type=int, default=64)
    g.add_argument("--output-tokens", type=int, default=128)
    g.add_argument("--zipf", type=float, default=0.9)
    g.add_argument("--seed", type=int, default=0)

    g = p.add_argument_group("power")
    g.add_argument("--power-interval", type=float, default=0.5)
    g.add_argument("--cpu-power-w", type=float, default=0.0,
                   help="CPU power estimate used when RAPL is unreadable")
    g.add_argument("--static-power-w", type=float, default=0.0,
                   help="constant for DRAM/SSD/fans/etc. added to avg_power_w")
    g.add_argument("--mock-gpu-power-w", type=float, default=300.0,
                   help="GPU power reported when no GPU is present (mock only)")

    g = p.add_argument_group("output")
    g.add_argument("--out", default="results/profile.csv")
    g.add_argument("--raw-dir", default=None, help="per-request JSONL (default: <out>_raw/)")
    g.add_argument("--resume", action="store_true", help="skip points already in --out")
    return p.parse_args(argv)


def run_point(server, args, workload, lru, rate, cache_gb, monitor, raw_path):
    """Run one rate on an already-warm server; return the CSV row."""
    log_off = server.log_offset()
    m_before = server.scrape_metrics()
    lru.reset_counters()

    monitor.start()
    power = {}

    def stop_power():
        power["r"] = monitor.stop()

    results = asyncio.run(run_load(
        server.base_url, args.model, workload, rate, args.duration,
        arrival_seed=args.seed * 7919 + int(rate * 1000),
        timeout_s=args.request_timeout, drain_timeout_s=args.drain_timeout,
        on_send=lru.access, on_issue_done=stop_power))
    pr = power.get("r") or monitor.stop()
    time.sleep(1.0)   # let the server flush its logs

    ok = [r for r in results if r.ok]
    ttfts = [r.ttft for r in ok]
    tpots = [r.tpot for r in ok if not math.isnan(r.tpot)]

    # Hit rate: LMCache log > Prometheus > client-side LRU estimate
    hit_rate, src = float("nan"), ""
    if server.cfg.cache_gb == 0:
        hit_rate, src = 0.0, "no-cache"
    else:
        if args.backend in ("vllm-lmcache", "mock"):
            h = parse_lmcache_hits(server.read_log_since(log_off))
            if h and h[1] > 0:
                hit_rate, src = h[0] / h[1], "lmcache-log"
        if not src:
            m = hit_rate_from_metrics(m_before, server.scrape_metrics())
            if m:
                hit_rate, src = m
        if not src:
            hit_rate, src = lru.hit_rate, "lru-estimate"

    with open(raw_path, "a") as f:
        for r in results:
            d = r.to_dict()
            d.update(cache_gb=cache_gb, rate=rate)
            f.write(json.dumps(d) + "\n")

    n_issued = len(results)
    total_w = pr.total_w
    return {
        "cache_size_tb": cache_gb / 1000.0,
        "request_rate": rate,
        "avg_ttft": round(statistics.mean(ttfts), 4) if ttfts else float("nan"),
        "avg_tpot": round(statistics.mean(tpots), 5) if tpots else float("nan"),
        "avg_power_w": round(total_w, 1),
        "hit_rate": round(hit_rate, 4),
        "cache_size_gb": cache_gb,
        "achieved_rate": round(len(ok) / args.duration, 4),
        "num_ok": len(ok),
        "num_err": n_issued - len(ok),
        "p50_ttft": round(_pct(ttfts, .5), 4), "p90_ttft": round(_pct(ttfts, .9), 4),
        "p99_ttft": round(_pct(ttfts, .99), 4),
        "p50_tpot": round(_pct(tpots, .5), 5), "p90_tpot": round(_pct(tpots, .9), 5),
        "p99_tpot": round(_pct(tpots, .99), 5),
        "gpu_power_w": round(pr.gpu_w, 1), "cpu_power_w": round(pr.cpu_w, 1),
        "static_power_w": pr.static_w,
        "energy_per_req_j": round(total_w * pr.duration_s / len(ok), 2) if ok else float("nan"),
        "power_source": f"gpu:{pr.gpu_source}/cpu:{pr.cpu_source}",
        "hit_rate_source": src,
        "hit_rate_lru_est": round(lru.hit_rate, 4),
        "avg_prompt_tokens": round(statistics.mean(r.prompt_tokens for r in ok), 1) if ok else 0,
        "avg_output_tokens": round(statistics.mean(r.output_tokens for r in ok), 1) if ok else 0,
        "backend": args.backend, "model": args.model,
        "lmcache_tier": args.lmcache_tier if args.backend == "vllm-lmcache" else "",
        "duration_s": args.duration,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main(argv=None):
    args = parse_args(argv)
    cache_sizes = _floats(args.cache_sizes_gb)
    rates = _floats(args.rates)
    warmup_rate = args.warmup_rate or statistics.median(rates)
    out = Path(args.out)
    raw_dir = Path(args.raw_dir) if args.raw_dir else out.with_name(out.stem + "_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    done = _done_points(out) if args.resume else set()

    bpt = args.kv_bytes_per_token or (
        None if args.backend == "mock" else kv_bytes_per_token_from_model(args.model)
    ) or 131072.0
    tok = _load_tokenizer(args.model, args.backend)
    workload = DocQAWorkload(args.num_docs, args.doc_tokens_min, args.doc_tokens_max,
                             args.question_tokens, args.output_tokens, args.zipf,
                             args.seed, tokenizer=tok)
    ws_gb = workload.working_set_tokens() * bpt / 1e9
    monitor = PowerMonitor(args.power_interval, args.cpu_power_w, args.static_power_w,
                           fallback_gpu_power_w=args.mock_gpu_power_w if args.backend == "mock" else 0.0)

    print(f"model={args.model} backend={args.backend} kv={bpt/1024:.1f} KiB/token")
    print(f"workload: {args.num_docs} docs, working set {ws_gb:.1f} GB of KV "
          f"(cache sizes {cache_sizes} GB)")
    print(f"power: {monitor.describe()}")
    print(f"points: {len(cache_sizes)} x {len(rates)}, "
          f"~{(len(cache_sizes) * (args.warmup + len(rates) * args.duration)) / 3600:.2f} h "
          f"of traffic + server start-ups")

    for cache_gb in cache_sizes:
        todo = [r for r in rates if (cache_gb, r) not in done]
        if not todo:
            print(f"[skip] cache={cache_gb} GB: all rates done")
            continue
        cfg = ServerConfig(
            backend=args.backend, model=args.model, cache_gb=cache_gb, port=args.port,
            log_path=str(raw_dir / f"server_{cache_gb:g}gb.log"),
            cache_dir=args.cache_dir, lmcache_tier=args.lmcache_tier,
            cpu_buffer_gb=args.cpu_buffer_gb, chunk_size=args.chunk_size,
            gpu_mem_util=args.gpu_mem_util, max_model_len=args.max_model_len,
            tensor_parallel=args.tp, gpu_prefix_caching=args.gpu_prefix_caching,
            kv_bytes_per_token=bpt, extra_args=args.server_arg)
        server = ManagedServer(cfg)
        print(f"\n=== cache={cache_gb} GB: starting server (log: {cfg.log_path})")
        t0 = time.time()
        server.start(timeout_s=args.server_timeout)
        print(f"    ready in {time.time() - t0:.0f}s")
        try:
            workload.reset()   # identical request stream for every cache size
            lru = LRUHitEstimator(cache_gb * 1e9, bpt, args.chunk_size)
            if args.warmup > 0:
                print(f"    warm-up {args.warmup:.0f}s @ {warmup_rate} req/s")
                asyncio.run(run_load(server.base_url, args.model, workload, warmup_rate,
                                     args.warmup, arrival_seed=args.seed + 12345,
                                     timeout_s=args.request_timeout,
                                     drain_timeout_s=args.drain_timeout,
                                     on_send=lru.access))
            for rate in todo:
                row = run_point(server, args, workload, lru, rate, cache_gb, monitor,
                                raw_dir / f"requests_{cache_gb:g}gb.jsonl")
                _append_row(out, row)
                print(f"    rate={rate:<5} ok={row['num_ok']:<4} err={row['num_err']:<3} "
                      f"TTFT={row['avg_ttft']:.3f}s (p90 {row['p90_ttft']:.3f}) "
                      f"TPOT={row['avg_tpot']*1000:.1f}ms hit={row['hit_rate']:.3f} "
                      f"[{row['hit_rate_source']}] P={row['avg_power_w']:.0f}W")
        finally:
            server.stop()
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
