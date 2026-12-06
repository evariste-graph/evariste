"""In-process LRU cache for live :class:`evariste.scanner.engine.Graph` objects."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from evariste.scanner.engine import Graph

_DEFAULT_MAX_ENTRIES = 50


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
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class GraphCache:
    """LRU cache mapping ``version → Graph``."""

    def __init__(self, max_entries: int = _DEFAULT_MAX_ENTRIES) -> None:
        if max_entries <= 0:
            raise ValueError(f"max_entries must be positive, got {max_entries}")
        self._max = max_entries
        self._data: "OrderedDict[str, Graph]" = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, version: str) -> Optional[Graph]:
        """Return the cached :class:`Graph` for ``version``, or ``None`` on miss."""
        with self._lock:
            graph = self._data.get(version)
            if graph is None:
                self._misses += 1
                return None
            self._data.move_to_end(version, last=True)
            self._hits += 1
            return graph

    def put(self, version: str, graph: Graph) -> None:
        """Insert (or refresh) an entry."""
        with self._lock:
            if version in self._data:
                self._data[version] = graph
                self._data.move_to_end(version, last=True)
                return
            self._data[version] = graph
            if len(self._data) > self._max:
                self._data.popitem(last=False)
                self._evictions += 1

    def evict(self, version: str) -> bool:
        """Remove a single entry."""
        with self._lock:
            return self._data.pop(version, None) is not None

    def clear(self) -> None:
        """Drop everything."""
        with self._lock:
            self._data.clear()

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                size=len(self._data),
                max_size=self._max,
            )
