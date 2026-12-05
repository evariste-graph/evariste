"""Snapshot retention: ``put`` keeps the newest snapshots per stream."""

from __future__ import annotations

from pathlib import Path

from evariste.graph.annotations import Annotation
from evariste.repositories import Store
from evariste.scanner.engine import Graph


def _versions(store: Store):
    return [m.version for m in store.snapshots.recent(limit=100)]


def _upload(store, version, at, stream=None, keep=3):
    store.snapshots.put(version, Graph().to_dict(), stream=stream, keep=keep)
    store.snapshots.set_uploaded_at(version, at)


def test_put_keeps_newest_per_stream(tmp_path: Path) -> None:
    store = Store(tmp_path / "workspace.db")
    try:
        for i in range(5):
            _upload(store, f"a{i}", 100 + i, stream="project:a")
        _upload(store, "b0", 50, stream="project:b")
        _upload(store, "n0", 40)

        assert _versions(store) == ["a4", "a3", "a2", "b0", "n0"]
        assert store.snapshots.prune("project:a", keep=3) == 0
    finally:
        store.close()


def test_prune_never_deletes_the_version_just_uploaded(tmp_path: Path) -> None:
    store = Store(tmp_path / "workspace.db")
    try:
        for i in range(3):
            _upload(store, f"v{i}", 200, stream="s")
        store.snapshots.put("a-new", Graph().to_dict(), stream="s", keep=1)
        store.snapshots.set_uploaded_at("a-new", 200)
        assert "a-new" in _versions(store)
    finally:
        store.close()


def test_reupload_without_stream_prunes_its_original_stream(tmp_path: Path) -> None:
    store = Store(tmp_path / "workspace.db")
    try:
        for i in range(3):
            _upload(store, f"v{i}", 100 + i, stream="s")
        _upload(store, "legacy", 1)
        store.snapshots.put("v0", Graph().to_dict(), keep=1)
        assert sorted(_versions(store)) == ["legacy", "v0"]
    finally:
        store.close()


def test_pruning_cascades_annotations(tmp_path: Path) -> None:
    store = Store(tmp_path / "workspace.db")
    try:
        _upload(store, "old", 1, stream="s")
        store.annotations.put("old", [Annotation(node_id="x", label="checked")])
        _upload(store, "new", 2, stream="s", keep=1)
        store.snapshots.prune("s", keep=1)
        assert _versions(store) == ["new"]
        assert store.annotations.list("old") == []
    finally:
        store.close()
