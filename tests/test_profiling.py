"""
Tests for the Part 2 profiling harness (no GPU needed: uses the mock server).
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "profiling"))

from data_loaders import load_profile_csv                       # noqa: E402
from server import (parse_lmcache_hits, parse_prometheus,       # noqa: E402
                    hit_rate_from_metrics, ManagedServer, ServerConfig)
from workload import DocQAWorkload, LRUHitEstimator             # noqa: E402
import profile_sweep                                            # noqa: E402


def test_workload_deterministic_and_reset():
    w = DocQAWorkload(num_docs=50, doc_tokens_min=100, doc_tokens_max=200, seed=3)
    a = [w.next_request().prompt for _ in range(20)]
    w.reset()
    b = [w.next_request().prompt for _ in range(20)]
    assert a == b
    w2 = DocQAWorkload(num_docs=50, doc_tokens_min=100, doc_tokens_max=200, seed=4)
    assert [w2.next_request().prompt for _ in range(20)] != a


def test_workload_zipf_reuse_and_prefix():
    w = DocQAWorkload(num_docs=100, doc_tokens_min=50, doc_tokens_max=60, zipf_s=1.0, seed=0)
    reqs = [w.next_request() for _ in range(2000)]
    counts = {}
    for r in reqs:
        counts[r.doc_id] = counts.get(r.doc_id, 0) + 1
    top = max(counts.values())
    assert top > 2000 / 100 * 5, "Zipf should concentrate on popular docs"
    same = [r for r in reqs if r.doc_id == reqs[0].doc_id][:2]
    doc = w.doc_text(reqs[0].doc_id)
    assert all(r.prompt.startswith(doc) for r in same)
    assert same[0].prompt != same[1].prompt


def test_lru_estimator():
    w = DocQAWorkload(num_docs=100, doc_tokens_min=512, doc_tokens_max=512, seed=0)
    bpt = 1000.0
    small = LRUHitEstimator(capacity_bytes=5 * 512 * bpt, kv_bytes_per_token=bpt)
    big = LRUHitEstimator(capacity_bytes=200 * 512 * bpt, kv_bytes_per_token=bpt)
    none = LRUHitEstimator(capacity_bytes=0, kv_bytes_per_token=bpt)
    for _ in range(3000):
        r = w.next_request()
        small.access(r); big.access(r); none.access(r)
    assert none.hit_rate == 0.0
    assert 0 < small.hit_rate < big.hit_rate < 1.0


def test_parse_lmcache_log_dedupes_by_request():
    log = (
        "INFO junk\n"
        "Reqid: cmpl-1, Total tokens 1000, LMCache hit tokens: 0, need to load: 0\n"
        "Reqid: cmpl-1, Total tokens 1000, LMCache hit tokens: 0, need to load: 0\n"
        "[2026] LMCache INFO: Reqid: cmpl-2, Total tokens 1000, LMCache hit tokens: 768, need to load: 768\n"
    )
    assert parse_lmcache_hits(log) == (768, 2000)
    assert parse_lmcache_hits("nothing here") is None


def test_prometheus_hit_rate():
    before = parse_prometheus('vllm:prefix_cache_hits_total{a="1"} 10\n'
                              'vllm:prefix_cache_queries_total{a="1"} 100\n')
    after = parse_prometheus('# HELP x\nvllm:prefix_cache_hits_total{a="1"} 60\n'
                             'vllm:prefix_cache_queries_total{a="1"} 200\n')
    hr, src = hit_rate_from_metrics(before, after)
    assert abs(hr - 0.5) < 1e-9 and "prefix_cache_hits" in src


def test_vllm_command_lmcache():
    with tempfile.TemporaryDirectory() as d:
        cfg = ServerConfig(backend="vllm-lmcache", model="m", cache_gb=50, cache_dir=d)
        cmd, env = ManagedServer(cfg).command_and_env()
        assert "--kv-transfer-config" in cmd and "--no-enable-prefix-caching" in cmd
        yaml = Path(env["LMCACHE_CONFIG_FILE"]).read_text()
        assert "max_local_disk_size: 50" in yaml and "local_disk:" in yaml
        cfg0 = ServerConfig(backend="vllm-lmcache", model="m", cache_gb=0, cache_dir=d)
        cmd0, _ = ManagedServer(cfg0).command_and_env()
        assert "--kv-transfer-config" not in cmd0 and "--no-enable-prefix-caching" in cmd0


def test_end_to_end_mock_sweep():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "profile.csv"
        args = ["--backend", "mock", "--port", "18765",
                "--cache-sizes-gb", "0,40", "--rates", "4,8",
                "--duration", "4", "--warmup", "4",
                "--num-docs", "60", "--doc-tokens-min", "1000", "--doc-tokens-max", "2000",
                "--output-tokens", "8", "--kv-bytes-per-token", "131072",
                "--out", str(out)]
        assert profile_sweep.main(args) == 0
        prof = load_profile_csv(str(out))
        assert len(prof) == 4
        by = {(e.cache_size_tb, e.request_rate): e for e in prof}
        nc, c = by[(0.0, 8.0)], by[(0.04, 8.0)]
        assert nc.hit_rate == 0.0 and c.hit_rate > 0.3
        assert c.avg_ttft < nc.avg_ttft
        assert all(e.avg_power_w > 0 for e in prof)

        # --resume skips everything that's already there
        assert profile_sweep.main(args + ["--resume"]) == 0
        assert len(load_profile_csv(str(out))) == 4


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)} tests passed")
