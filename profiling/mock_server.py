"""
Tiny fake OpenAI-compatible server for testing the profiling harness on a
laptop. Simulates: serialized prefill (faster on cache hits), per-token decode,
an LRU KV cache of `--cache-gb`, LMCache-style log lines, and /metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import OrderedDict

from aiohttp import web

DOC_RE = re.compile(r"^Document (\d+):")


class MockEngine:
    def __init__(self, a):
        self.a = a
        self.capacity = a.cache_gb * 1e9
        self.used = 0.0
        self.cache: OrderedDict[int, float] = OrderedDict()
        self._lock = None
        self.hits = 0
        self.queries = 0

    @property
    def prefill_lock(self) -> asyncio.Lock:
        if self._lock is None:          # create inside the server's event loop
            self._lock = asyncio.Lock()
        return self._lock

    def lookup(self, prompt: str) -> tuple[int, int]:
        n_tokens = len(prompt.split())
        m = DOC_RE.match(prompt)
        if not m or self.capacity <= 0:
            return 0, n_tokens
        doc = int(m.group(1))
        doc_part = prompt.split("\n\nQuestion", 1)[0]
        doc_tokens = (len(doc_part.split()) // self.a.chunk_size) * self.a.chunk_size
        size = doc_tokens * self.a.kv_bytes_per_token
        if doc in self.cache:
            self.cache.move_to_end(doc)
            return doc_tokens, n_tokens
        if 0 < size <= self.capacity:
            while self.used + size > self.capacity and self.cache:
                _, s = self.cache.popitem(last=False)
                self.used -= s
            self.cache[doc] = size
            self.used += size
        return 0, n_tokens


async def completions(request: web.Request):
    eng: MockEngine = request.app["engine"]
    a = eng.a
    body = await request.json()
    prompt, max_tokens = body["prompt"], int(body.get("max_tokens", 16))
    rid = f"cmpl-{id(request)}-{time.time_ns()}"
    hit, total = eng.lookup(prompt)
    eng.hits += hit
    eng.queries += total
    print(f"Reqid: {rid}, Total tokens {total}, LMCache hit tokens: {hit}, "
          f"need to load: {hit}", flush=True)

    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    async with eng.prefill_lock:
        await asyncio.sleep((total - hit) / a.prefill_tok_per_s + hit / a.load_tok_per_s)

    def chunk(obj):
        return ("data: " + json.dumps(obj) + "\n\n").encode()

    for i in range(max_tokens):
        await resp.write(chunk({"id": rid, "choices": [{"index": 0, "text": f" t{i}"}]}))
        await asyncio.sleep(a.decode_s_per_tok)
    await resp.write(chunk({"id": rid, "choices": [], "usage": {
        "prompt_tokens": total, "completion_tokens": max_tokens}}))
    await resp.write(b"data: [DONE]\n\n")
    return resp


async def health(_):
    return web.Response(text="ok")


async def metrics(request):
    eng: MockEngine = request.app["engine"]
    return web.Response(text=(
        f"vllm:prefix_cache_hits_total{{model=\"m\"}} {eng.hits}\n"
        f"vllm:prefix_cache_queries_total{{model=\"m\"}} {eng.queries}\n"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default="mock")
    p.add_argument("--cache-gb", type=float, default=0.0)
    p.add_argument("--kv-bytes-per-token", type=float, default=131072.0)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--prefill-tok-per-s", type=float, default=20000.0)
    p.add_argument("--load-tok-per-s", type=float, default=200000.0)
    p.add_argument("--decode-s-per-tok", type=float, default=0.002)
    a = p.parse_args()
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app["engine"] = MockEngine(a)
    app.router.add_post("/v1/completions", completions)
    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    print(f"mock server on :{a.port} cache={a.cache_gb} GB", flush=True)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    sys.exit(main())
