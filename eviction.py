"""
Cache eviction policies: LRU, FIFO, and LCS (Least Carbon Savings).
Implements the scoring from Equations 7-9 of the paper.
"""

from dataclasses import dataclass, field
from collections import OrderedDict
from typing import Protocol


@dataclass
class CacheEntry:
    """A cached KV context."""
    key: str
    size_bytes: int
    token_count: int
    hit_count: int = 0
    accu_tokens: int = 0        # accumulated tokens reused across hits
    insert_time: int = 0        # tick when inserted
    last_access_time: int = 0   # tick of last access


class EvictionPolicy(Protocol):
    def on_insert(self, entry: CacheEntry, tick: int) -> None: ...
    def on_access(self, key: str, tokens_reused: int, tick: int) -> None: ...
    def evict(self, tick: int) -> str: ...
    def has(self, key: str) -> bool: ...


class FIFOPolicy:
    """First In, First Out."""

    def __init__(self):
        self.entries: OrderedDict[str, CacheEntry] = OrderedDict()

    def on_insert(self, entry: CacheEntry, tick: int) -> None:
        entry.insert_time = tick
        entry.last_access_time = tick
        self.entries[entry.key] = entry

    def on_access(self, key: str, tokens_reused: int, tick: int) -> None:
        if key in self.entries:
            e = self.entries[key]
            e.hit_count += 1
            e.accu_tokens += tokens_reused
            e.last_access_time = tick

    def evict(self, tick: int) -> str:
        if not self.entries:
            return ""
        key, _ = self.entries.popitem(last=False)
        return key

    def has(self, key: str) -> bool:
        return key in self.entries

    def remove(self, key: str) -> None:
        self.entries.pop(key, None)

    def size(self) -> int:
        return len(self.entries)


class LRUPolicy:
    """Least Recently Used."""

    def __init__(self):
        self.entries: OrderedDict[str, CacheEntry] = OrderedDict()

    def on_insert(self, entry: CacheEntry, tick: int) -> None:
        entry.insert_time = tick
        entry.last_access_time = tick
        self.entries[entry.key] = entry

    def on_access(self, key: str, tokens_reused: int, tick: int) -> None:
        if key in self.entries:
            e = self.entries[key]
            e.hit_count += 1
            e.accu_tokens += tokens_reused
            e.last_access_time = tick
            self.entries.move_to_end(key)

    def evict(self, tick: int) -> str:
        if not self.entries:
            return ""
        key, _ = self.entries.popitem(last=False)
        return key

    def has(self, key: str) -> bool:
        return key in self.entries

    def remove(self, key: str) -> None:
        self.entries.pop(key, None)

    def size(self) -> int:
        return len(self.entries)


class LCSPolicy:
    """
    Least Carbon Savings (Eq 7).
    Score = (#Token × #Hit) / (Size × Age)
    Evicts the entry with the lowest score.
    """

    def __init__(self):
        self.entries: dict[str, CacheEntry] = {}

    def on_insert(self, entry: CacheEntry, tick: int) -> None:
        entry.insert_time = tick
        entry.last_access_time = tick
        self.entries[entry.key] = entry

    def on_access(self, key: str, tokens_reused: int, tick: int) -> None:
        if key in self.entries:
            e = self.entries[key]
            e.hit_count += 1
            e.accu_tokens += tokens_reused
            e.last_access_time = tick

    def _score(self, entry: CacheEntry, tick: int) -> float:
        age = max(1, tick - entry.insert_time)
        size = max(1, entry.size_bytes)
        tokens = max(0, entry.accu_tokens)
        hits = max(0, entry.hit_count)
        return (tokens * hits) / (size * age)

    def evict(self, tick: int) -> str:
        if not self.entries:
            return ""
        worst_key = min(self.entries, key=lambda k: self._score(self.entries[k], tick))
        del self.entries[worst_key]
        return worst_key

    def has(self, key: str) -> bool:
        return key in self.entries

    def remove(self, key: str) -> None:
        self.entries.pop(key, None)

    def size(self) -> int:
        return len(self.entries)


class CacheSimulator:
    """
    Simulates a cache with a given capacity and eviction policy.
    Processes a stream of requests and tracks hits/misses/evictions.
    """

    def __init__(self, capacity_bytes: int, policy: EvictionPolicy):
        self.capacity = capacity_bytes
        self.policy = policy
        self.used_bytes = 0
        self.total_requests = 0
        self.total_hits = 0
        self.total_tokens_reused = 0
        self.total_evictions = 0
        self.entries: dict[str, CacheEntry] = {}

    def request(self, key: str, token_count: int, size_bytes: int, tick: int) -> bool:
        """
        Process a cache request. Returns True if hit, False if miss.
        On miss, inserts the entry (evicting if needed).
        """
        self.total_requests += 1

        if self.policy.has(key):
            self.total_hits += 1
            self.total_tokens_reused += token_count
            self.policy.on_access(key, token_count, tick)
            return True

        # Miss: insert new entry
        entry = CacheEntry(key=key, size_bytes=size_bytes, token_count=token_count)

        # Evict until there's room
        while self.used_bytes + size_bytes > self.capacity and self.policy.size() > 0:
            evicted_key = self.policy.evict(tick)
            if evicted_key and evicted_key in self.entries:
                self.used_bytes -= self.entries[evicted_key].size_bytes
                del self.entries[evicted_key]
                self.total_evictions += 1

        if self.used_bytes + size_bytes <= self.capacity:
            self.policy.on_insert(entry, tick)
            self.entries[key] = entry
            self.used_bytes += size_bytes

        return False

    def resize(self, new_capacity: int, tick: int) -> int:
        """Resize cache. Returns number of evictions."""
        self.capacity = new_capacity
        evictions = 0
        while self.used_bytes > self.capacity and self.policy.size() > 0:
            evicted_key = self.policy.evict(tick)
            if evicted_key and evicted_key in self.entries:
                self.used_bytes -= self.entries[evicted_key].size_bytes
                del self.entries[evicted_key]
                evictions += 1
                self.total_evictions += 1
        return evictions

    @property
    def hit_rate(self) -> float:
        return self.total_hits / self.total_requests if self.total_requests > 0 else 0.0

    def stats(self) -> dict:
        return {
            "total_requests": self.total_requests,
            "total_hits": self.total_hits,
            "hit_rate": self.hit_rate,
            "total_tokens_reused": self.total_tokens_reused,
            "total_evictions": self.total_evictions,
            "used_bytes": self.used_bytes,
            "capacity": self.capacity,
        }
