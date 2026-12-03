"""Where a new symbol sits, read off the graph that is already there.

A module's children are mostly functions, a class's children are
methods, and the same shape shows up one level up. That histogram
is the placement: the new node takes the modal kind, hangs off the
parent with a ``contains`` edge, and is likely to call the same
hubs its siblings already call.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from evariste.graph.model import Graph, Node


def repo_report(graph: Graph) -> Dict[str, object]:
    """Names of the repos in this snapshot, plus a kind census.

    Tagged scans (``node.repo`` set by a multi-repo rescan) use
    that tag. A single-root scan leaves ``repo`` empty; the next
    path segment after the shared directory prefix is the name,
    so ``evariste-backend`` and ``evariste-frontend`` still show
    up as two repos.
    """
    tagged = sorted({n.repo for n in graph.nodes.values() if n.repo})
    if tagged:
        groups: Dict[str, List[Node]] = {name: [] for name in tagged}
        for node in graph.nodes.values():
            if node.repo:
                groups[node.repo].append(node)
        names = tagged
    else:
        labels = _inferred_labels(graph)
        groups = {name: [] for name in labels.values()}
        for node in graph.nodes.values():
            label = labels.get(id(node))
            if label:
                groups.setdefault(label, []).append(node)
        names = sorted(groups)
    census = []
    for name in names:
        nodes = groups.get(name, [])
        kinds: Dict[str, int] = dict(Counter(n.kind for n in nodes))
        census.append({"name": name, "nodes": len(nodes), "by_kind": kinds})
    return {"repos": names, "repo_census": census}


def anticipate(
    graph: Graph,
    *,
    file: str,
    name: str,
    kind: Optional[str] = None,
) -> Dict[str, object]:
    """Predict the node a new symbol would become.

    ``file`` is a repo-relative path (``src/app.py``) or a suffix
    of ``Node.file``. ``name`` is the symbol. ``kind`` overrides
    the histogram; when it is omitted the parent's children decide
    (a module full of functions predicts a function).
    """
    module = _module_for_file(graph, file)
    parent = module
    if module is not None and kind == "function":
        classes = [n for n in _children(graph, module) if n.kind == "class"]
        if len(classes) == 1:
            parent = classes[0]
    children = _children(graph, parent) if parent is not None else []
    child_kinds = Counter(n.kind for n in children)
    up = _children(graph, _parent_node(graph, parent)) if parent is not None else []
    up_kinds = Counter(n.kind for n in up)
    predicted = kind or _modal_kind(parent, child_kinds)
    if parent is None:
        module_id = _module_id_from_path(file)
        predicted_id = f"{module_id}.{name}" if predicted != "module" else module_id
        contains = {
            "source": module_id,
            "target": predicted_id,
            "kind": "contains",
        } if predicted != "module" else None
        new_file = True
    else:
        predicted_id = f"{parent.id}.{name}"
        contains = {
            "source": parent.id,
            "target": predicted_id,
            "kind": "contains",
        }
        new_file = False
    return {
        "file": file,
        "name": name,
        "new_file": new_file,
        "parent": None if parent is None else parent.id,
        "parent_kind": None if parent is None else parent.kind,
        "predicted_kind": predicted,
        "predicted_id": predicted_id,
        "contains": contains,
        "child_kinds": dict(child_kinds),
        "parent_sibling_kinds": dict(up_kinds),
        "likely_callees": _sibling_hubs(graph, children),
    }


def _children(graph: Graph, parent: Optional[Node]) -> List[Node]:
    if parent is None:
        return []
    return [n for n in graph.nodes.values() if n.parent == parent.id]


def _parent_node(graph: Graph, node: Optional[Node]) -> Optional[Node]:
    if node is None or not node.parent:
        return None
    return graph.nodes.get(node.parent)


def _modal_kind(parent: Optional[Node], child_kinds: Counter) -> str:
    """The kind this place usually contains.

    A class with any children is a method slot (function). A module
    takes the most common child kind, and a function when it is
    empty — that is the shape of almost every file in the graph.
    """
    if parent is not None and parent.kind == "class":
        return "function"
    ranked = [
        (count, kind) for kind, count in child_kinds.items()
        if kind != "module"
    ]
    if not ranked:
        return "function"
    ranked.sort(reverse=True)
    return ranked[0][1]


def _module_for_file(graph: Graph, file: str) -> Optional[Node]:
    needle = file.replace("\\", "/").lstrip("./")
    if not needle:
        return None
    hits: List[Node] = []
    for node in graph.nodes.values():
        if node.kind != "module" or not node.file:
            continue
        norm = node.file.replace("\\", "/")
        if norm.endswith("/" + needle) or norm.endswith(needle):
            hits.append(node)
    if not hits:
        return None
    hits.sort(key=lambda n: len(n.file or ""))
    return hits[0]


def _module_id_from_path(file: str) -> str:
    path = Path(file.replace("\\", "/").lstrip("./"))
    stem = path.with_suffix("")
    return ".".join(stem.parts) or path.stem or "module"


def _sibling_hubs(graph: Graph, children: Iterable[Node], limit: int = 3) -> List[Dict[str, object]]:
    """Callees the sibling functions already share, most common first."""
    ids = {n.id for n in children if n.kind in {"function", "endpoint"}}
    if not ids:
        return []
    counts: Counter = Counter()
    for edge in graph.edges:
        if edge.kind == "call" and edge.source in ids:
            counts[edge.target] += 1
    return [{"id": node_id, "calls": count} for node_id, count in counts.most_common(limit)]


def _inferred_labels(graph: Graph) -> Dict[int, str]:
    """Map ``id(node)`` → directory name after the shared path prefix."""
    files = [
        (node, (node.file or "").replace("\\", "/").split("/"))
        for node in graph.nodes.values()
        if node.file
    ]
    if not files:
        return {}
    parts = [p for _, p in files]
    shared = 0
    for column in zip(*parts):
        if len(set(column)) == 1:
            shared += 1
        else:
            break
    labels: Dict[int, str] = {}
    for node, pieces in files:
        if len(pieces) > shared:
            labels[id(node)] = pieces[shared]
    return labels
