"""Tests for :class:`evariste.services.graph_cache.GraphCache`.

The cache is small and synchronous, so tests are surgical: each one
exercises one observable behavior (LRU eviction, per-tenant evict,
stats accuracy) without dragging in the rest of the gateway stack.
"""

from __future__ import annotations

import pytest

from evariste.services.graph_cache import GraphCache
from evariste.scanner.engine import Graph


def _g() -> Graph:
    """Helper: a fresh Graph instance — identity-distinct so tests
    can assert which exact object came back."""
    return Graph()


def test_get_returns_none_on_empty_cache() -> None:
    cache = GraphCache()
    assert cache.get("tnt_a", "v1") is None
    stats = cache.stats()
    assert stats.misses == 1 and stats.hits == 0


def test_put_then_get_returns_same_instance() -> None:
    cache = GraphCache()
    g = _g()
    cache.put("tnt_a", "v1", g)
    # Identity check — we do NOT want the cache to defensively-copy
    # the Graph, because deep-copying a 10k-node graph on every fetch
    # would defeat the entire point of caching.
    got = cache.get("tnt_a", "v1")
    assert got is g
    stats = cache.stats()
    assert stats.hits == 1 and stats.misses == 0
    assert pytest.approx(stats.hit_rate, abs=1e-9) == 1.0


def test_lru_evicts_least_recently_used_first() -> None:
    cache = GraphCache(max_entries=2)
    a, b, c = _g(), _g(), _g()
    cache.put("t", "a", a)
    cache.put("t", "b", b)
    # Touch 'a' so 'b' becomes the LRU candidate. ``move_to_end`` is
    # what get() uses internally; if that were missing this assertion
    # would flip and we'd notice.
    assert cache.get("t", "a") is a
    cache.put("t", "c", c)
    # 'b' is now evicted, 'a' and 'c' remain.
    assert cache.get("t", "b") is None
    assert cache.get("t", "a") is a
    assert cache.get("t", "c") is c
    assert cache.stats().evictions == 1


def test_re_put_same_key_does_not_count_as_eviction() -> None:
    cache = GraphCache(max_entries=2)
    cache.put("t", "v", _g())
    cache.put("t", "v", _g())
    cache.put("t", "v", _g())
    assert cache.stats().evictions == 0
    # Cache size never goes above 1 because we kept replacing the
    # same key. This catches a bug where ``put`` on an existing key
    # would add a new entry instead of refreshing.
    assert cache.stats().size == 1


def test_evict_single_entry() -> None:
    cache = GraphCache()
    cache.put("t", "v", _g())
    assert cache.evict("t", "v") is True
    assert cache.evict("t", "v") is False    # already gone
    assert cache.get("t", "v") is None


def test_evict_tenant_drops_all_versions_for_one_tenant_only() -> None:
    cache = GraphCache()
    cache.put("alpha", "v1", _g())
    cache.put("alpha", "v2", _g())
    cache.put("beta",  "v1", _g())
    dropped = cache.evict_tenant("alpha")
    assert dropped == 2
    assert cache.get("alpha", "v1") is None
    assert cache.get("alpha", "v2") is None
    # Beta's entry must survive — this is the assertion that catches
    # the canonical "off-by-one in the prefix-match" bug where an
    # over-eager evictor would drop unrelated tenants.
    assert cache.get("beta", "v1") is not None


def test_zero_max_entries_is_rejected_at_construction() -> None:
    # Defensive: a max=0 cache is a footgun (every put immediately
    # evicts), and we'd rather fail loudly at startup than serve a
    # quietly-broken cache for hours.
    with pytest.raises(ValueError):
        GraphCache(max_entries=0)


def test_clear_drops_everything() -> None:
    cache = GraphCache()
    cache.put("a", "1", _g())
    cache.put("b", "1", _g())
    cache.clear()
    assert cache.stats().size == 0


def test_hit_rate_when_no_calls_yet() -> None:
    # The "first request after boot" guard — division by zero would
    # crash the /v1/health endpoint that surfaces cache stats.
    cache = GraphCache()
    assert cache.stats().hit_rate == 0.0
