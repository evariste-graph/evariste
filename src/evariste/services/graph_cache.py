"""In-process LRU cache for live :class:`evariste.scanner.engine.Graph` objects.

A single gateway process can serve many tenants. Re-deserializing a
graph from SQLite on every WS handshake works (~10ms for a 10k-node
project) but adds up: a busy IDE reconnects dozens of times per day,
and we'd rather burn that latency once per (tenant, version) and reuse
the in-memory object thereafter.

This module is a thin wrapper around :class:`collections.OrderedDict`
that gives us:

* keyed lookup by ``(tenant_id, version)`` — the version is the
  content hash of the canonical graph, see
  :func:`evariste.graph.digest.canonical_version`;
* size-capped eviction (LRU) so a tenant who scans-uploads-replaces
  on every keystroke can't OOM the gateway;
* a manual :meth:`evict_tenant` for "subscription cancelled, drop
  every snapshot for this customer" flows.

The cache is *deliberately* non-async: the lookup itself is O(1) and
purely CPU-bound, so wrapping it in a coroutine just buys overhead.
Callers in async code paths can call these methods directly — they
don't release the event loop, but they finish in microseconds.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Tuple

from evariste.scanner.engine import Graph

# Default LRU size. Holds ~50 hot tenants in RAM at once. At ~5MB per
# 10k-node graph that's a 250MB ceiling — comfortable for a Fly.io
# 1GB instance with room left for FastAPI / Uvicorn workers / SQLite
# page cache. Tunable via ``GraphCache(max_entries=N)``.
_DEFAULT_MAX_ENTRIES = 50


# Composite cache key. Defining it once here means the rest of the
# server code doesn't have to re-tuple at every call site, and a
# typo like ``cache.get(version, tenant_id)`` (wrong order) is a
# type error rather than a silent miss.
CacheKey = Tuple[str, str]   # (tenant_id, version)


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache counters. Returned by :meth:`GraphCache.stats`
    for the ``/v1/health`` endpoint and structured logs."""

    hits: int
    misses: int
    evictions: int
    size: int
    max_size: int

    @property
    def hit_rate(self) -> float:
        # Keep this guard against the "first request after boot" case
        # where both hits and misses are zero — division would explode.
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class GraphCache:
    """LRU cache mapping ``(tenant_id, version) → Graph``.

    Thread-safe. The hot path (``get``) is a single dict lookup
    plus an :meth:`OrderedDict.move_to_end` to refresh recency, both
    under one mutex acquisition. We don't bother with read-write
    locks — the critical section is on the order of ~µs and contention
    above the lock matters more in benchmarks than in production.
    """

    def __init__(self, max_entries: int = _DEFAULT_MAX_ENTRIES) -> None:
        if max_entries <= 0:
            # A zero/negative cap would mean "evict on every put",
            # which is silly enough that the user almost certainly
            # made a typo. Better to fail loudly at startup than to
            # serve a quietly-broken cache for hours.
            raise ValueError(f"max_entries must be positive, got {max_entries}")
        self._max = max_entries
        self._data: "OrderedDict[CacheKey, Graph]" = OrderedDict()
        self._lock = threading.Lock()
        # Counters are simple ints because we only ever increment under
        # the lock, so we don't need atomic primitives.
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    # --------------------------------------------------------------- #
    # Lookup / store                                                  #
    # --------------------------------------------------------------- #

    def get(self, tenant_id: str, version: str) -> Optional[Graph]:
        """Return the cached :class:`Graph` for the given key, or
        ``None`` on miss. A hit moves the entry to the MRU end of the
        LRU list so the next eviction reaches for older entries first.
        """
        key: CacheKey = (tenant_id, version)
        with self._lock:
            graph = self._data.get(key)
            if graph is None:
                self._misses += 1
                return None
            # MRU bookkeeping: move_to_end(last=True) is O(1) on
            # OrderedDict and is the canonical way to mark recency.
            self._data.move_to_end(key, last=True)
            self._hits += 1
            return graph

    def put(self, tenant_id: str, version: str, graph: Graph) -> None:
        """Insert (or refresh) an entry. If the cache is full, the
        least-recently-used entry is evicted to make room."""
        key: CacheKey = (tenant_id, version)
        with self._lock:
            if key in self._data:
                # Re-inserting an existing key is just a recency bump;
                # the underlying Graph object reference is replaced in
                # case the caller is feeding us a fresh deserialization.
                self._data[key] = graph
                self._data.move_to_end(key, last=True)
                return
            self._data[key] = graph
            if len(self._data) > self._max:
                # popitem(last=False) pops the LRU end. We don't need
                # the evicted graph for anything (the SQLite store is
                # the source of truth), so just discard it.
                self._data.popitem(last=False)
                self._evictions += 1

    # --------------------------------------------------------------- #
    # Manual invalidation                                             #
    # --------------------------------------------------------------- #

    def evict(self, tenant_id: str, version: str) -> bool:
        """Remove a single entry. Returns ``True`` if it was present.
        Useful when the agent uploads a new scan and the gateway wants
        to drop the now-stale predecessor entry."""
        with self._lock:
            return self._data.pop((tenant_id, version), None) is not None

    def evict_tenant(self, tenant_id: str) -> int:
        """Remove every cached entry for a tenant. Called on
        subscription cancellation / API-key revocation so a kicked
        customer cannot keep serving from the warm cache while their
        account is being torn down. Returns the number of entries
        dropped."""
        with self._lock:
            doomed = [k for k in self._data if k[0] == tenant_id]
            for k in doomed:
                self._data.pop(k, None)
            return len(doomed)

    def clear(self) -> None:
        """Drop everything. Test-only entry point; production code
        should use the more surgical evictors above so we don't lose
        unrelated tenants' warm graphs."""
        with self._lock:
            self._data.clear()

    # --------------------------------------------------------------- #
    # Introspection                                                   #
    # --------------------------------------------------------------- #

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                size=len(self._data),
                max_size=self._max,
            )

    def __contains__(self, key: CacheKey) -> bool:   # pragma: no cover — tiny
        with self._lock:
            return key in self._data

    def __len__(self) -> int:   # pragma: no cover — tiny
        with self._lock:
            return len(self._data)
