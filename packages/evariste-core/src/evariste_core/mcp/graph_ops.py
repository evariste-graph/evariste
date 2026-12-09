"""Graph walks shared by the tool handlers: edges in/out, BFS, node rendering."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from evariste_core.mcp.constants import MAX_LIMIT
from evariste_core.mcp.context import short_node_label
from evariste_core.graph.model import current_graph
from evariste_core.scanner.engine import Edge, Node

# Kept local to this module (rather than bolted onto Graph) because they exist purely to shape output for an.


_CALLABLE_KINDS = frozenset({"function", "endpoint"})


def outgoing_edges(node_id: str, *, kinds: Optional[Sequence[str]] = None) -> List[Edge]:
    return [e for e in current_graph().edges
            if e.source == node_id and (kinds is None or e.kind in kinds)]


def incoming_edges(node_id: str, *, kinds: Optional[Sequence[str]] = None) -> List[Edge]:
    return [e for e in current_graph().edges
            if e.target == node_id and (kinds is None or e.kind in kinds)]


def format_observed_params(fn: Node, *, max_per_param: int = 8) -> List[str]:
    """Render the ``observed`` set of each function parameter as one line per parameter that has observations."""
    if not fn.params:
        return []
    out: List[str] = []
    for pname, p in fn.params.items():
        observed = (p or {}).get("observed") or []
        if not observed:
            continue
        if len(observed) > max_per_param:
            shown = observed[:max_per_param]
            tail = f", … (+{len(observed) - max_per_param})"
        else:
            shown = observed
            tail = ""
        joined = ", ".join(shown) + tail
        out.append(f"    observed: {pname} ∈ {{{joined}}}")
    return out


def ensure_node(node_id: str) -> Node:
    """Raise a helpful error if ``node_id`` isn't in the graph."""
    nodes = current_graph().nodes
    node = nodes.get(node_id)
    if node is not None:
        return node
    # Bridge "owner/repo::pkg.sym" ↔ "owner__repo.pkg.sym" ↔ "pkg.sym".
    if "::" in node_id:
        repo_part, rest = node_id.split("::", 1)
        alt = f"{repo_part.replace('/', '__')}.{rest}"
        if alt in nodes:
            return nodes[alt]
        if rest in nodes:
            return nodes[rest]
    elif "__" in node_id and "." in node_id:
        head, rest = node_id.split(".", 1)
        alt = f"{head.replace('__', '/', 1)}::{rest}"
        if alt in nodes:
            return nodes[alt]
    bare = node_id.split("::")[-1]
    dot_suf = "." + bare
    sep_suf = "::" + bare
    exact = [n for nid, n in nodes.items() if nid.endswith(sep_suf) or nid.endswith(dot_suf)]
    if len(exact) == 1:
        return exact[0]
    tail = node_id.rsplit(".", 1)[-1].lower()
    candidates = [n.id for n in nodes.values()
                  if tail and tail in n.id.lower()]
    hint = ""
    if candidates:
        hint = " Closest matches: " + ", ".join(candidates[:3])
    raise KeyError(f"unknown node id: {node_id!r}." + hint)


def bfs(
    start: str,
    *,
    direction: str,                       # "out" | "in"
    depth: int,
    kinds: Optional[Sequence[str]] = None,
    max_nodes: int = MAX_LIMIT,
) -> Tuple[List[str], List[Edge]]:
    """Bounded BFS over :data:`GRAPH` edges."""
    visited: List[str] = [start]
    visited_set = {start}
    edges_used: List[Edge] = []
    frontier: List[str] = [start]
    for _ in range(max(depth, 0)):
        next_frontier: List[str] = []
        for node_id in frontier:
            step = outgoing_edges(node_id, kinds=kinds) if direction == "out" \
                else incoming_edges(node_id, kinds=kinds)
            for e in step:
                other = e.target if direction == "out" else e.source
                edges_used.append(e)
                if other not in visited_set:
                    visited_set.add(other)
                    visited.append(other)
                    next_frontier.append(other)
                    if len(visited) >= max_nodes:
                        return visited, edges_used
        frontier = next_frontier
        if not frontier:
            break
    return visited, edges_used


def node_out(node: Node) -> Dict[str, Any]:
    """Compact, LLM-friendly view of one node."""
    out: Dict[str, Any] = {
        "id": node.id,
        "label": node.label,
        "kind": node.kind,
        "short_label": short_node_label(node.id),
    }
    if node.file:
        from evariste_core.mcp.format import rel_path
        out["file"] = rel_path(node.file)
    if node.line is not None:
        out["line"] = node.line
    if node.route:
        out["route"] = node.route
    if getattr(node, "repo", None):
        out["repo"] = node.repo
    if node.parent:
        out["parent"] = node.parent
    if node.annotation:
        out["annotation"] = node.annotation
    return out
