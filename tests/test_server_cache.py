"""Tests for :class:`evariste.services.graph_cache.GraphCache`."""

from __future__ import annotations

from evariste.scanner.engine import Graph
from evariste.services.graph_cache import GraphCache


def _g() -> Graph:
    return Graph()


def test_get_returns_none_on_empty_cache() -> None:
    cache = GraphCache()
    assert cache.get("v1") is None
    stats = cache.stats()
    assert stats.misses == 1 and stats.hits == 0


def test_put_then_get_returns_same_instance() -> None:
    cache = GraphCache()
    g = _g()
    cache.put("v1", g)
    got = cache.get("v1")
    assert got is g
    stats = cache.stats()
    assert stats.hits == 1 and stats.misses == 0
    assert abs(stats.hit_rate - 1.0) < 1e-9


def test_lru_evicts_least_recently_used_first() -> None:
    cache = GraphCache(max_entries=2)
    a, b, c = _g(), _g(), _g()
    cache.put("a", a)
    cache.put("b", b)
    assert cache.get("a") is a
    cache.put("c", c)
    assert cache.get("b") is None
    assert cache.get("a") is a
    assert cache.get("c") is c
    assert cache.stats().evictions == 1


def test_re_put_same_key_does_not_count_as_eviction() -> None:
    cache = GraphCache(max_entries=2)
    cache.put("v", _g())
    cache.put("v", _g())
    cache.put("v", _g())
    assert cache.stats().evictions == 0
    assert cache.stats().size == 1


def test_evict_single_entry() -> None:
    cache = GraphCache()
    cache.put("v", _g())
    assert cache.evict("v") is True
    assert cache.evict("v") is False
    assert cache.get("v") is None


def test_zero_max_entries_is_rejected_at_construction() -> None:
    try:
        GraphCache(max_entries=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_clear_drops_everything() -> None:
    cache = GraphCache()
    cache.put("1", _g())
    cache.put("2", _g())
    cache.clear()
    assert cache.stats().size == 0


def test_hit_rate_when_no_calls_yet() -> None:
    cache = GraphCache()
    assert cache.stats().hit_rate == 0.0
