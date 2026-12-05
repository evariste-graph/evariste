"""In-process LRU cache for live :class:`evariste.scanner.engine.Graph` objects."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Tuple

from evariste.scanner.engine import Graph

# Default LRU size.
_DEFAULT_MAX_ENTRIES = 50


# Composite cache key.
CacheKey = Tuple[str, str]   # (tenant_id, version)


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache counters."""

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
    """LRU cache mapping ``(tenant_id, version) → Graph``."""

    def __init__(self, max_entries: int = _DEFAULT_MAX_ENTRIES) -> None:
        if max_entries <= 0:
            # A zero/negative cap would mean "evict on every put", which is silly enough that the user almost certainly.
            raise ValueError(f"max_entries must be positive, got {max_entries}")
        self._max = max_entries
        self._data: "OrderedDict[CacheKey, Graph]" = OrderedDict()
        self._lock = threading.Lock()
        # Counters are simple ints because we only ever increment under
        # the lock, so we don't need atomic primitives.
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    # Lookup / store

    def get(self, tenant_id: str, version: str) -> Optional[Graph]:
        """Return the cached :class:`Graph` for the given key, or ``None`` on miss."""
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
        """Insert (or refresh) an entry."""
        key: CacheKey = (tenant_id, version)
        with self._lock:
            if key in self._data:
                # Re-inserting an existing key is just a recency bump; the underlying Graph object reference is replaced in.
                self._data[key] = graph
                self._data.move_to_end(key, last=True)
                return
            self._data[key] = graph
            if len(self._data) > self._max:
                # popitem(last=False) pops the LRU end.
                self._data.popitem(last=False)
                self._evictions += 1

    # Manual invalidation

    def evict(self, tenant_id: str, version: str) -> bool:
        """Remove a single entry."""
        with self._lock:
            return self._data.pop((tenant_id, version), None) is not None

    def evict_tenant(self, tenant_id: str) -> int:
        """Remove every cached entry for a tenant."""
        with self._lock:
            doomed = [k for k in self._data if k[0] == tenant_id]
            for k in doomed:
                self._data.pop(k, None)
            return len(doomed)

    def clear(self) -> None:
        """Drop everything."""
        with self._lock:
            self._data.clear()

    # Introspection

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
