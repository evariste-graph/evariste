"""Workspace root detection and repo-relative path formatting for a :class:`Graph`.

Lives in :mod:`evariste.graph` (the lowest layer) so ``scanner``, ``mcp``,
``agent``, and ``services`` can all relativize source paths without upward
imports.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from evariste.graph.model import Graph, current_graph


def _git_root(folder: str, _cache: Dict[str, str] = {}) -> str:
    """Nearest folder at or above ``folder`` holding ``.git``; ``''`` if none."""
    if folder in _cache:
        return _cache[folder]
    probe, found = folder, ""
    while probe and probe != os.path.dirname(probe):
        if os.path.exists(os.path.join(probe, ".git")):
            found = probe
            break
        probe = os.path.dirname(probe)
    _cache[folder] = found
    return found


def compute_graph_root(graph: Graph) -> str:
    """Folder holding every scanned file, so paths print repo-relative."""
    files = [n.file for n in graph.nodes.values() if n.file and os.path.isabs(n.file)]
    if not files:
        return ""
    try:
        root = os.path.commonpath(files)
    except ValueError:
        return ""
    root = root if not os.path.isfile(root) else os.path.dirname(root)
    # A few files from outside the workspace must not pull the root up
    # to $HOME: descend while one folder holds >=90% of scanned files.
    while True:
        heads: Dict[str, int] = {}
        for f in files:
            if f.startswith(root + os.sep):
                rest = f[len(root) + 1:]
                if os.sep in rest:
                    head = rest.split(os.sep, 1)[0]
                    heads[head] = heads.get(head, 0) + 1
        if not heads:
            break
        head, count = max(heads.items(), key=lambda kv: kv[1])
        if count * 10 < len(files) * 9:
            break
        root = os.path.join(root, head)
    # Single git checkout: print paths relative to its repo root.
    repo_roots = {_git_root(os.path.dirname(f)) for f in {os.path.dirname(p) for p in files}}
    if len(repo_roots) == 1:
        only = next(iter(repo_roots))
        if only and root.startswith(only):
            return only
    return root


def graph_root(graph: Optional[Graph] = None) -> str:
    """Return (and cache per node-count) the common workspace root of ``graph``."""
    g = graph if graph is not None else current_graph()
    if g is None or not g.nodes:
        return ""
    cached = getattr(g, "_cached_graph_root", None)
    n_nodes = len(g.nodes)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == n_nodes:
        return cached[1]
    root = compute_graph_root(g)
    try:
        g._cached_graph_root = (n_nodes, root)  # type: ignore[attr-defined]
    except AttributeError:
        pass
    return root


def rel_path(path: Any, graph: Optional[Graph] = None) -> str:
    """Convert an absolute source path into a clean repo-relative POSIX path."""
    if not path:
        return ""
    s = str(path)
    if not os.path.isabs(s):
        return s.replace("\\", "/")
    root = graph_root(graph)
    if root:
        norm_s = os.path.normpath(s)
        norm_r = os.path.normpath(root)
        if norm_s == norm_r:
            return os.path.basename(norm_s)
        prefix = norm_r.rstrip(os.sep) + os.sep
        if norm_s.startswith(prefix):
            return norm_s[len(prefix):].replace("\\", "/")
    return s.replace("\\", "/")
