"""Multi-service / microservice mesh view over the shared code graph."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from evariste_core.graph.model import Graph, Node, REPO_ID_SEP, strip_repo
from evariste_core.analysis.log_coverage import log_report


# Pseudo-service name for nodes that have no repo tag (single-repo scan, or external library stubs added by.
_UNTAGGED_SERVICE: str = "<untagged>"


# Records


@dataclass(frozen=True)
class ServiceSummary:
    """Per-service rollup returned by :func:`mesh_report`."""
    name: str
    nodes: int
    functions: int
    classes: int
    modules: int
    endpoints: int
    endpoint_routes: List[str] = field(default_factory=list)
    log_verdict: str = "pass"          # "pass" | "warn" | "fail"
    log_critical_gaps: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Helpers


def _service_of(node: Node) -> str:
    """Return the service bucket a node belongs to."""
    if node.repo:
        return node.repo
    head, _tail = strip_repo(node.id or "")
    return head or _UNTAGGED_SERVICE


def _service_scope(name: str) -> Optional[str]:
    """Translate a service name into a ``log_report(scope=…)`` prefix."""
    if name == _UNTAGGED_SERVICE:
        return None
    return f"{name}{REPO_ID_SEP}"


# Per-service summary


def _bucket_nodes_by_service(graph: Graph) -> Dict[str, List[Node]]:
    """Group every node by its service name, in insertion order."""
    buckets: Dict[str, List[Node]] = defaultdict(list)
    for node in graph.nodes.values():
        buckets[_service_of(node)].append(node)
    return buckets


def _summarise_service(
    graph: Graph, name: str, nodes: List[Node],
) -> ServiceSummary:
    """One rollup: counts, routes, log verdict."""
    kinds: Counter = Counter(n.kind for n in nodes)
    endpoint_routes = sorted({
        n.route for n in nodes
        if n.kind == "endpoint" and n.route
    })
    scope = _service_scope(name)
    rpt = log_report(graph, scope=scope, include_info=False)
    verdict = rpt["verdict"]
    critical = rpt["summary"]["critical_gaps"]
    return ServiceSummary(
        name=name,
        nodes=len(nodes),
        functions=kinds.get("function", 0),
        classes=kinds.get("class", 0),
        modules=kinds.get("module", 0),
        endpoints=kinds.get("endpoint", 0),
        endpoint_routes=endpoint_routes,
        log_verdict=verdict,
        log_critical_gaps=critical,
    )


# Cross-service edges + drift


def _cross_service_edges(graph: Graph) -> List[Dict[str, Any]]:
    """``calls_http`` edges whose source + target are in different services."""
    out: List[Dict[str, Any]] = []
    for edge in graph.edges:
        if edge.kind != "calls_http":
            continue
        src = graph.nodes.get(edge.source)
        dst = graph.nodes.get(edge.target)
        if src is None or dst is None:
            continue
        src_svc = _service_of(src)
        dst_svc = _service_of(dst)
        if src_svc == dst_svc:
            continue
        out.append({
            "from": edge.source,
            "from_service": src_svc,
            "to": edge.target,
            "to_service": dst_svc,
            "route": dst.route,
            "call_lines": list(edge.call_lines),
        })
    out.sort(key=lambda e: (e["from_service"], e["to_service"], e["from"]))
    return out


def _dangling_http_calls(graph: Graph) -> List[Dict[str, Any]]:
    """Frontend ``http_calls`` sites that didn't match any endpoint."""
    matched: Set[Tuple[str, int]] = set()
    for edge in graph.edges:
        if edge.kind != "calls_http":
            continue
        for line in edge.call_lines:
            matched.add((edge.source, int(line)))

    out: List[Dict[str, Any]] = []
    for node in graph.nodes.values():
        if not node.http_calls:
            continue
        for hc in node.http_calls:
            line = int(hc.get("line") or 0)
            if (node.id, line) in matched or hc.get("test") or hc.get("outbound"):
                continue
            out.append({
                "from": node.id,
                "from_service": _service_of(node),
                "method": hc.get("method"),
                "url": hc.get("url"),
                "line": line or None,
            })
    out.sort(key=lambda d: (d["from_service"], d["from"], d["line"] or 0))
    return out


# Topology


def _topology(cross_edges: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Edge-count adjacency, suitable for a Mermaid diagram."""
    counts: Counter = Counter()
    for edge in cross_edges:
        counts[(edge["from_service"], edge["to_service"])] += 1
    nodes: Set[str] = set()
    edges_out: List[Dict[str, Any]] = []
    for (src, dst), n in sorted(counts.items()):
        nodes.add(src)
        nodes.add(dst)
        edges_out.append({"from": src, "to": dst, "count": int(n)})
    return {"nodes": sorted(nodes), "edges": edges_out}


# Public API


def _overall_verdict(summaries: List[ServiceSummary]) -> str:
    """Collapse per-service log verdicts into one project-wide call."""
    verdict = "pass"
    for s in summaries:
        if s.log_verdict == "fail":
            return "fail"
        if s.log_verdict == "warn":
            verdict = "warn"
    return verdict


def mesh_report(graph: Graph) -> Dict[str, Any]:
    """Top-level view used by the ``mesh`` MCP tool."""
    buckets = _bucket_nodes_by_service(graph)
    summaries = [
        _summarise_service(graph, name, buckets[name])
        for name in sorted(buckets)
    ]
    cross = _cross_service_edges(graph)
    dangling = _dangling_http_calls(graph)
    topo = _topology(cross)
    real = [s for s in summaries if s.name != _UNTAGGED_SERVICE]
    is_mesh = len(real) > 0 and (len(real) > 1 or len(summaries) == 1)
    return {
        "is_mesh": is_mesh,
        "services_count": len(summaries),
        "services": [s.to_dict() for s in summaries],
        "cross_service_edges": cross,
        "dangling_http_calls": dangling,
        "topology": topo,
        "overall_log_verdict": _overall_verdict(summaries),
    }
