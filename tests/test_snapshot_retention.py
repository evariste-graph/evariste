"""Snapshot retention: ``put`` keeps the newest snapshots per (tenant, stream)."""

from __future__ import annotations

from pathlib import Path

import pytest

from evariste.graph.annotations import Annotation
from evariste.repositories import Store
from evariste.scanner.engine import Graph


@pytest.fixture
def store(tmp_path: Path):
    s = Store(tmp_path / "tenants.db")
    yield s
    s.close()


def _versions(store: Store, tenant_id: str):
    return [m.version for m in store.snapshots.recent(tenant_id, limit=100)]


def _upload(store, tenant_id, version, at, stream=None, keep=3):
    store.snapshots.put(tenant_id, version, Graph().to_dict(), stream=stream, keep=keep)
    store.snapshots.set_uploaded_at(tenant_id, version, at)


def test_put_keeps_newest_per_stream(store) -> None:
    tenant, _ = store.tenants.create()
    for i in range(5):
        _upload(store, tenant.id, f"a{i}", 100 + i, stream="project:a")
    _upload(store, tenant.id, "b0", 50, stream="project:b")
    _upload(store, tenant.id, "n0", 40)

    assert _versions(store, tenant.id) == ["a4", "a3", "a2", "b0", "n0"]
    assert store.snapshots.prune(tenant.id, "project:a", keep=3) == 0


def test_prune_never_deletes_the_version_just_uploaded(store) -> None:
    tenant, _ = store.tenants.create()
    for i in range(3):
        _upload(store, tenant.id, f"v{i}", 200, stream="s")
    store.snapshots.put(tenant.id, "a-new", Graph().to_dict(), stream="s", keep=1)
    store.snapshots.set_uploaded_at(tenant.id, "a-new", 200)
    assert "a-new" in _versions(store, tenant.id)


def test_reupload_without_stream_prunes_its_original_stream(store) -> None:
    tenant, _ = store.tenants.create()
    for i in range(3):
        _upload(store, tenant.id, f"v{i}", 100 + i, stream="s")
    _upload(store, tenant.id, "legacy", 1)
    store.snapshots.put(tenant.id, "v0", Graph().to_dict(), keep=1)
    assert sorted(_versions(store, tenant.id)) == ["legacy", "v0"]


def test_pruning_cascades_annotations(store) -> None:
    tenant, _ = store.tenants.create()
    _upload(store, tenant.id, "old", 1, stream="s")
    store.annotations.put(tenant.id, "old", [Annotation(node_id="x", label="checked")])
    _upload(store, tenant.id, "new", 2, stream="s", keep=1)
    store.snapshots.prune(tenant.id, "s", keep=1)
    assert _versions(store, tenant.id) == ["new"]
    assert store.annotations.list(tenant.id, "old") == []
