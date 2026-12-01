"""
Synthetic prefix-reuse workload (document-QA style) for KV-cache profiling.

Each request = <shared document> + <unique question>. Documents are drawn from
a Zipf distribution, so popular documents are reused often and their KV cache
is worth keeping. The document comes first, so its KV chunks form a reusable
prefix for LMCache / prefix caching.

The request sequence is fully determined by the seed, so every cache size in a
sweep sees exactly the same stream of requests.
"""

from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class Request:
    req_id: int
    doc_id: int
    prompt: str
    doc_tokens: int        # tokens in the reusable prefix (target)
    prompt_tokens: int     # total prompt tokens (target)
    max_tokens: int


def _make_vocab(rng: random.Random, n: int = 4000) -> list[str]:
    letters = "abcdefghijklmnopqrstuvwxyz"
    vocab = set()
    while len(vocab) < n:
        vocab.add("".join(rng.choice(letters) for _ in range(rng.randint(3, 9))))
    return sorted(vocab)


class DocQAWorkload:
    def __init__(
        self,
        num_docs: int = 400,
        doc_tokens_min: int = 2000,
        doc_tokens_max: int = 6000,
        question_tokens: int = 64,
        output_tokens: int = 128,
        zipf_s: float = 0.9,
        seed: int = 0,
        tokenizer=None,
    ):
        self.num_docs = num_docs
        self.question_tokens = question_tokens
        self.output_tokens = output_tokens
        self.tokenizer = tokenizer
        self.seed = seed

        meta_rng = random.Random(seed)
        self.vocab = _make_vocab(meta_rng)
        self.doc_lengths = [
            meta_rng.randint(doc_tokens_min, doc_tokens_max) for _ in range(num_docs)
        ]
        # Random popularity ranking so doc id != popularity rank
        ranks = list(range(num_docs))
        meta_rng.shuffle(ranks)
        weights = [1.0 / (ranks[d] + 1) ** zipf_s for d in range(num_docs)]
        total = sum(weights)
        self.doc_probs = [w / total for w in weights]
        cum, acc = [], 0.0
        for w in weights:
            acc += w
            cum.append(acc)
        self._cum = cum
        self._doc_cache: dict[int, str] = {}
        self.reset()

    def reset(self):
        self._rng = random.Random(self.seed + 1)
        self._next_id = 0

    # ---- text generation -------------------------------------------------
    def _words(self, rng: random.Random, n: int) -> str:
        return " ".join(rng.choice(self.vocab) for _ in range(n))

    def _fit_tokens(self, text: str, n_tokens: int) -> str:
        """Truncate text to exactly n_tokens using the real tokenizer if available."""
        if self.tokenizer is None:
            return " ".join(text.split()[:n_tokens])
        ids = self.tokenizer.encode(text, add_special_tokens=False)[:n_tokens]
        return self.tokenizer.decode(ids)

    def doc_text(self, doc_id: int) -> str:
        if doc_id not in self._doc_cache:
            rng = random.Random(self.seed * 1_000_003 + doc_id)
            n = self.doc_lengths[doc_id]
            # Without a tokenizer we treat 1 word ~= 1 token (only used by mock/tests)
            n_words = n if self.tokenizer is None else int(n * 0.8) + 16
            body = self._words(rng, n_words)
            text = f"Document {doc_id}:\n" + body
            self._doc_cache[doc_id] = self._fit_tokens(text, n)
        return self._doc_cache[doc_id]

    # ---- request stream --------------------------------------------------
    def next_request(self) -> Request:
        rid = self._next_id
        self._next_id += 1
        doc_id = self._rng.choices(range(self.num_docs), cum_weights=self._cum)[0]
        q = self._words(self._rng, self.question_tokens)
        prompt = (
            self.doc_text(doc_id)
            + f"\n\nQuestion {rid}: {q}?\nAnswer:"
        )
        doc_tokens = self.doc_lengths[doc_id]
        return Request(
            req_id=rid,
            doc_id=doc_id,
            prompt=prompt,
            doc_tokens=doc_tokens,
            prompt_tokens=doc_tokens + self.question_tokens + 6,
            max_tokens=self.output_tokens,
        )

    def working_set_tokens(self) -> int:
        return sum(self.doc_lengths)


class LRUHitEstimator:
    """
    Client-side estimate of the KV-cache hit rate: an LRU cache of documents
    with capacity in bytes. Used as a fallback when the server doesn't report
    hits, and as a sanity check against the server-reported number.
    """

    def __init__(self, capacity_bytes: float, kv_bytes_per_token: float, chunk_tokens: int = 256):
        self.capacity = capacity_bytes
        self.bpt = kv_bytes_per_token
        self.chunk = chunk_tokens
        self.used = 0.0
        self.entries: OrderedDict[int, float] = OrderedDict()
        self.hit_tokens = 0
        self.total_tokens = 0

    def reset_counters(self):
        self.hit_tokens = 0
        self.total_tokens = 0

    def access(self, req: Request) -> int:
        cached_tokens = (req.doc_tokens // self.chunk) * self.chunk
        size = cached_tokens * self.bpt
        hit = 0
        if req.doc_id in self.entries:
            self.entries.move_to_end(req.doc_id)
            hit = cached_tokens
        elif 0 < size <= self.capacity:
            while self.used + size > self.capacity and self.entries:
                _, s = self.entries.popitem(last=False)
                self.used -= s
            self.entries[req.doc_id] = size
            self.used += size
        self.hit_tokens += hit
        self.total_tokens += req.prompt_tokens
        return hit

    @property
    def hit_rate(self) -> float:
        return self.hit_tokens / self.total_tokens if self.total_tokens else 0.0
