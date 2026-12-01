"""
Open-loop Poisson load generator against an OpenAI-compatible /v1/completions
endpoint (vLLM). Streams every response to measure TTFT and TPOT per request.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, asdict
from typing import Callable

import aiohttp

from workload import DocQAWorkload, Request


@dataclass
class RequestResult:
    req_id: int
    doc_id: int
    ok: bool
    send_time: float
    ttft: float = float("nan")
    tpot: float = float("nan")
    latency: float = float("nan")
    prompt_tokens: int = 0
    output_tokens: int = 0
    error: str = ""

    def to_dict(self):
        return asdict(self)


async def _send_one(session: aiohttp.ClientSession, url: str, model: str,
                    req: Request, timeout_s: float) -> RequestResult:
    payload = {
        "model": model,
        "prompt": req.prompt,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,          # vLLM extension: fixed output length
    }
    res = RequestResult(req.req_id, req.doc_id, ok=False, send_time=time.time())
    t0 = time.perf_counter()
    first = None
    last = None
    n_chunks = 0
    try:
        async with session.post(url, json=payload,
                                timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            if resp.status != 200:
                res.error = f"HTTP {resp.status}: {(await resp.text())[:200]}"
                return res
            buf = b""
            async for raw in resp.content.iter_any():
                buf += raw
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        continue
                    obj = json.loads(data)
                    choices = obj.get("choices") or []
                    if choices and choices[0].get("text"):
                        now = time.perf_counter()
                        if first is None:
                            first = now
                        last = now
                        n_chunks += 1
                    usage = obj.get("usage")
                    if usage:
                        res.prompt_tokens = usage.get("prompt_tokens", 0)
                        res.output_tokens = usage.get("completion_tokens", 0)
    except Exception as e:  # timeout, connection reset, ...
        res.error = f"{type(e).__name__}: {e}"[:200]
        return res

    end = time.perf_counter()
    if first is None:
        res.error = "no tokens received"
        return res
    if not res.output_tokens:
        res.output_tokens = n_chunks
    res.ok = True
    res.ttft = first - t0
    res.latency = end - t0
    if res.output_tokens > 1:
        res.tpot = ((last or end) - first) / (res.output_tokens - 1)
    return res


async def run_load(
    base_url: str,
    model: str,
    workload: DocQAWorkload,
    rate: float,
    duration_s: float,
    arrival_seed: int = 0,
    timeout_s: float = 600.0,
    drain_timeout_s: float = 300.0,
    on_send: Callable[[Request], None] | None = None,
    on_issue_done: Callable[[], None] | None = None,
) -> list[RequestResult]:
    """
    Issue requests with Poisson arrivals at `rate` req/s for `duration_s`,
    then wait (up to drain_timeout_s) for in-flight requests to finish.
    `on_issue_done` fires when the issuing window ends (used to stop the
    power monitor so power reflects steady state, not the drain tail).
    """
    url = base_url.rstrip("/") + "/v1/completions"
    rng = random.Random(arrival_seed)
    tasks: list[asyncio.Task] = []
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as session:
        start = time.perf_counter()
        next_t = start + rng.expovariate(rate)
        while next_t - start < duration_s:
            delay = next_t - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            req = workload.next_request()
            if on_send:
                on_send(req)
            tasks.append(asyncio.create_task(_send_one(session, url, model, req, timeout_s)))
            next_t += rng.expovariate(rate)
        remaining = start + duration_s - time.perf_counter()
        if remaining > 0:
            await asyncio.sleep(remaining)
        if on_issue_done:
            on_issue_done()
        done, pending = await asyncio.wait(tasks, timeout=drain_timeout_s) if tasks else (set(), set())
        for t in pending:
            t.cancel()
        results = []
        for t in tasks:
            if t in done and not t.cancelled() and t.exception() is None:
                results.append(t.result())
        n_timeout = len(pending)
    for _ in range(n_timeout):
        results.append(RequestResult(-1, -1, ok=False, send_time=0.0, error="drain timeout"))
    return results
