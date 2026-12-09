"""What changed in the code between a project's consecutive scans."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from evariste_core.graph.model import Graph

_KINDS = ("endpoint", "function", "class")
_CACHE: "OrderedDict[Tuple[Optional[str], str, str], Dict[str, Any]]" = OrderedDict()
_CACHE_SIZE = 256


def _name(node: Any) -> str:
    return node.route or node.label


def diff_graphs(old: Graph, new: Graph) -> Dict[str, Any]:
    # A repo that appears or leaves is one line, not hundreds of symbols.
    repos_old = {n.repo for n in old.nodes.values() if n.repo}
    repos_new = {n.repo for n in new.nodes.values() if n.repo}
    shared = repos_old & repos_new

    def keep(n: Any) -> bool:
        return n.kind in _KINDS and (not n.repo or n.repo in shared)

    before = {k: n for k, n in old.nodes.items() if keep(n)}
    after = {k: n for k, n in new.nodes.items() if keep(n)}
    added = [after[k] for k in after.keys() - before.keys()]
    removed = [before[k] for k in before.keys() - after.keys()]
    changed = [
        after[k] for k in after.keys() & before.keys()
        if (after[k].signature or "") != (before[k].signature or "")
        or (after[k].route or "") != (before[k].route or "")
    ]
    files = sorted({n.file.rsplit("/", 1)[-1] for n in added + removed + changed if n.file})

    def routes(nodes: List[Any]) -> List[str]:
        return sorted(n.route for n in nodes if n.kind == "endpoint" and n.route)

    def symbols(nodes: List[Any]) -> List[str]:
        return sorted(_name(n) for n in nodes if n.kind != "endpoint")

    return {
        "repos_added": sorted(repos_new - repos_old),
        "repos_removed": sorted(repos_old - repos_new),
        "routes_added": routes(added),
        "routes_removed": routes(removed),
        "routes_changed": routes(changed),
        "symbols_added": symbols(added),
        "symbols_removed": symbols(removed),
        "symbols_changed": symbols(changed),
        "files": files,
    }


def cached_diff(store: Any, *args: str) -> Optional[Dict[str, Any]]:
    """Diff two snapshots, supporting both ``(store, old_v, new_v)`` and ``(store, tenant_id, old_v, new_v)``."""
    if len(args) == 2:
        tenant_id: Optional[str] = None
        old_v, new_v = args
    elif len(args) == 3:
        tenant_id, old_v, new_v = args
    else:
        raise TypeError(f"cached_diff expects 3 or 4 arguments, got {len(args) + 1}")
    key = (tenant_id, old_v, new_v)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    if tenant_id is not None:
        old = store.snapshots.load_graph(tenant_id, old_v)
        new = store.snapshots.load_graph(tenant_id, new_v)
    else:
        old = store.snapshots.load_graph(old_v)
        new = store.snapshots.load_graph(new_v)
    if old is None or new is None:
        return None
    out = diff_graphs(old, new)
    _CACHE[key] = out
    if len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return out


def is_empty(diff: Dict[str, Any]) -> bool:
    return not any(diff[k] for k in diff if k != "files")
