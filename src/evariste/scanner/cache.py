"""On-disk scan cache.

Consecutive agent steps rarely change the repository, so a scan keyed by
file contents turns N+1 scans into 1 scan + N hash checks.

Key: SHA-256 over the Évariste version, :data:`CACHE_FORMAT_VERSION` and
every ``(relative path, content hash)`` under the scan roots. Any changed
byte or version bump gives a new key, so a hit is never stale.

Layout: ``~/.evariste/cache/<rootname>-<hash8>/<fingerprint>.json``
(``EVARISTE_CACHE_DIR`` overrides the base). Old fingerprints are kept, so
switching branches back does not rescan.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from evariste.graph.model import Edge, Graph, Node
from evariste.scanner.engine import _iter_source_files, scan

# Bump when the shape of a cached graph changes (Node fields, edge kinds,
# detectors): the fingerprint covers source bytes, not scanner behavior.
CACHE_FORMAT_VERSION = "3"

_NODE_FIELDS = frozenset(f.name for f in fields(Node))
_EDGE_FIELDS = frozenset(f.name for f in fields(Edge))


def cache_root() -> Path:
    """Where caches live; ``EVARISTE_CACHE_DIR`` sandboxes tests and benches."""
    override = os.environ.get("EVARISTE_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".evariste" / "cache"


def ev_version() -> str:
    """Installed Évariste version, or ``"unknown"`` if it can't be imported."""
    try:
        from evariste import __version__
        return str(__version__)
    except Exception:
        return "unknown"


def project_fingerprint(roots: Iterable[Path]) -> str:
    """16 hex chars that change iff a source file under ``roots`` or the
    Évariste version changes. Paths are sorted and relative to each root, so
    traversal order and the parent folder's name don't matter."""
    h = hashlib.sha256()
    for part in (ev_version(), CACHE_FORMAT_VERSION):
        h.update(part.encode() + b"\0")
    for root in roots:
        root = Path(root).resolve()
        if not root.exists():
            continue
        rel_base = root if root.is_dir() else root.parent
        for f in sorted(_iter_source_files(root)):
            try:
                content = f.read_bytes()
            except OSError:
                continue
            try:
                rel = f.relative_to(rel_base).as_posix()
            except ValueError:
                rel = f.as_posix()
            h.update(rel.encode() + b"\0")
            h.update(hashlib.sha256(content).digest())
    return h.hexdigest()[:16]


def _cache_file(roots: Iterable[Path], fingerprint: str) -> Path:
    """``<root name>-<hash of all roots>`` keeps two projects named ``app`` apart."""
    resolved = [Path(r).resolve() for r in roots]
    name = resolved[0].name if resolved else "unknown"
    digest = hashlib.sha256("\0".join(map(str, resolved)).encode()).hexdigest()[:8]
    return cache_root() / f"{name}-{digest}" / f"{fingerprint}.json"


def serialize_graph(graph: Graph, *, sources: bool = True) -> Dict[str, Any]:
    """Graph → JSON-friendly dict, as stored in the cache and uploaded.

    ``sources`` carries the scanned file text, so the hosted gateway can
    answer ``excerpt`` / ``call_sites`` without the checkout on disk.
    """
    payload = {
        "format": CACHE_FORMAT_VERSION,
        "ev_version": ev_version(),
        "nodes": [n.to_dict() for n in graph.nodes.values()],
        "edges": [e.to_dict() for e in graph.edges],
        "warnings": list(graph.warnings),
        "hook_calls": [list(h) for h in getattr(graph, "_ts_hook_calls", [])],
    }
    if sources and graph.sources:
        payload["sources"] = dict(graph.sources)
    return payload


def deserialize_graph(payload: Dict[str, Any], graph: Graph) -> None:
    """Merge a serialized payload into ``graph`` through ``add_node`` and
    ``add_edge``, so a partly filled graph behaves like a fresh scan.

    Unknown fields are dropped: the hosted gateway reads blobs that a newer
    agent may have written, and failing the handshake would be worse.
    """
    for nd in payload.get("nodes", []):
        graph.add_node(Node(**{k: v for k, v in nd.items() if k in _NODE_FIELDS}))
    for ed in payload.get("edges", []):
        graph.add_edge(Edge(**{k: v for k, v in ed.items() if k in _EDGE_FIELDS}))
    stored = payload.get("sources")
    if isinstance(stored, dict):
        graph.sources.update({str(k): str(v) for k, v in stored.items()})
    built = payload.get("evariste_version")
    if isinstance(built, str) and built:
        graph.built_with = built
    for message in payload.get("warnings") or []:
        graph.warn(str(message))
    # React hook calls for ``react_hooks``: without them a cached or
    # uploaded graph reports no findings at all.
    hooks = [h for h in payload.get("hook_calls") or [] if isinstance(h, list) and len(h) >= 6]
    if hooks:
        sink = getattr(graph, "_ts_hook_calls", None)
        if sink is None:
            sink = []
            graph._ts_hook_calls = sink  # type: ignore[attr-defined]
        sink.extend(hooks)


def scan_cached(
    roots: Iterable[str | os.PathLike],
    *,
    graph: Optional[Graph] = None,
    external: bool = False,
) -> Graph:
    """``scan`` every root, memoized on disk by :func:`project_fingerprint`.

    Best effort: an I/O error or format mismatch falls back to a real scan.
    A fresh ``Graph()`` is used unless one is passed, so scanning B after A
    can never write A's nodes into B's cache file.
    """
    graph = graph if graph is not None else Graph()
    root_paths = [Path(r) for r in roots]
    try:
        fp = project_fingerprint(root_paths)
        cache_file: Optional[Path] = _cache_file(root_paths, fp)
    except Exception:
        fp, cache_file = "", None

    if cache_file is not None and cache_file.is_file():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            if payload.get("format") == CACHE_FORMAT_VERSION:
                deserialize_graph(payload, graph)
                return graph
        except Exception:
            pass  # unreadable: rescan; the write below replaces it

    for r in root_paths:
        if r.exists():
            scan(str(r), graph=graph, external=external)

    if cache_file is not None and fp:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".tmp")
            # The files are on this disk: the local cache needs no copy of them.
            tmp.write_text(json.dumps(serialize_graph(graph, sources=False)), encoding="utf-8")
            tmp.replace(cache_file)  # atomic: readers never see a partial file
        except Exception:
            pass
    return graph
