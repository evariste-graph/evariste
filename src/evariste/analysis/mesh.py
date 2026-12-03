"""Multi-service / microservice mesh view over the shared code graph.

Composes existing primitives — zero scanner changes.  Reads
:attr:`Node.repo` (set at scan time by
:func:`evariste.agent.local._scan_workspace_to_payload`) and the
``calls_http`` edges the front/back linker already resolves, then
rolls them up into a per-service summary + inter-service edge list.

The view answers four questions in one call:

1. **What services are in the mesh?** — distinct ``Node.repo`` tags,
   plus the ``<untagged>`` bucket for nodes without a repo attribute.
2. **What does each service expose, and is its logging triageable?**
   Per-service counts (``functions`` / ``classes`` / ``endpoints``)
   plus the :mod:`evariste.analysis.log_coverage` verdict scoped to that
   service's node prefix.
3. **Who calls whom?** — ``calls_http`` edges whose source and
   target belong to different services, aggregated into a topology
   suitable for a Mermaid / Graphviz diagram.
4. **What's drifting?** — ``http_calls`` sites on the frontend that
   didn't match any backend route; the single highest-signal source
   of inter-service breakage.

Deliberately *out of scope* in v1:

* Cross-service runtime correlation.  Events today are dicts stored
  per-tenant; grouping by a ``trace_id`` requires the customer to
  instrument propagation (OpenTelemetry W3C traceparent header on
  outbound HTTP + an interceptor on inbound).  When they do, the
  trace_id is already free-form metadata on the event dict and a
  future ``streams kind=trace trace_id=…`` can group over it.  See
  :mod:`evariste.services.events` for the schema.
* Cross-tenant query (one trace spanning N tenants = N services on
  the gateway).  The tenancy model today isolates by tenant_id; a
  "mesh view" that spans tenants would need a service-mesh-owner
  scope.  Scoped out — single-tenant workspace scan is the first
  real customer today.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from evariste.graph.model import Graph, Node, REPO_ID_SEP, strip_repo
from evariste.analysis.log_coverage import log_report


# Pseudo-service name for nodes that have no repo tag (single-repo
# scan, or external library stubs added by the resolver).  Keeps the
# mesh view a dict-of-services even when the input isn't actually a
# mesh — the caller gets exactly one ``<untagged>`` entry.
_UNTAGGED_SERVICE: str = "<untagged>"


# --------------------------------------------------------------------------- #
# Records                                                                     #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ServiceSummary:
    """Per-service rollup returned by :func:`mesh_report`.

    Fields are stable across refactors — a dashboard or CI script
    pinning on them should keep working.  New fields may be added
    (always optional / with defaults); existing ones won't move.
    """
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


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _service_of(node: Node) -> str:
    """Return the service bucket a node belongs to.

    ``Node.repo`` is the authoritative tag (set at scan time by the
    workspace scanner); the ``{repo}::`` id prefix is parsed as a
    fallback so older snapshots missing the explicit field still
    resolve correctly.  Nothing match? → :data:`_UNTAGGED_SERVICE`.
    """
    if node.repo:
        return node.repo
    head, _tail = strip_repo(node.id or "")
    return head or _UNTAGGED_SERVICE


def _service_scope(name: str) -> Optional[str]:
    """Translate a service name into a ``log_report(scope=…)`` prefix.

    Real service → ``"{name}::"`` so only its own nodes match.
    ``<untagged>`` → ``None``: no prefix filter, log_report would
    include everything, which is wrong for a scoped verdict.  Return
    ``None`` and let the caller special-case.
    """
    if name == _UNTAGGED_SERVICE:
        return None
    return f"{name}{REPO_ID_SEP}"


# --------------------------------------------------------------------------- #
# Per-service summary                                                         #
# --------------------------------------------------------------------------- #


def _bucket_nodes_by_service(graph: Graph) -> Dict[str, List[Node]]:
    """Group every node by its service name, in insertion order."""
    buckets: Dict[str, List[Node]] = defaultdict(list)
    for node in graph.nodes.values():
        buckets[_service_of(node)].append(node)
    return buckets


def _summarise_service(
    graph: Graph, name: str, nodes: List[Node],
) -> ServiceSummary:
    """One rollup: counts, routes, log verdict.

    Log verdict uses the shared :func:`log_report` with the service's
    qname prefix as scope.  ``include_info=False`` keeps the critical/
    warning distinction clean — a service shouldn't go yellow because
    of 60 long pure-logic helpers.  For the ``<untagged>`` bucket
    ``scope`` is ``None`` and the sub-report runs over the whole
    graph — the right answer when the input is a single-repo scan
    (there's nothing else to count) and still accurate when it's a
    mesh with a tail of unresolved nodes (the stub targets have no
    log data anyway, so they don't contribute gaps).
    """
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


# --------------------------------------------------------------------------- #
# Cross-service edges + drift                                                 #
# --------------------------------------------------------------------------- #


def _cross_service_edges(graph: Graph) -> List[Dict[str, Any]]:
    """``calls_http`` edges whose source + target are in different services.

    Returned list is sorted by (from_service, to_service, from) so a
    diff between two runs of the tool is readable — a new cross-
    service dependency shows up at a stable position in the list.
    """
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
    """Frontend ``http_calls`` sites that didn't match any endpoint.

    This is the single highest-signal source of inter-service drift.
    When ``svc-web`` fetches ``/api/orders`` and ``svc-api`` never
    exposed that route (typo / method mismatch / deleted endpoint),
    the ``calls_http`` linker will NOT emit an edge, and the call
    site stays on ``Node.http_calls`` as an unresolved intent.

    We rebuild the "which sites got matched?" index by walking the
    ``calls_http`` edges once and recording ``(source_id, line)``
    pairs; any ``http_calls`` entry missing from that index is
    reported here.
    """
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


# --------------------------------------------------------------------------- #
# Topology                                                                    #
# --------------------------------------------------------------------------- #


def _topology(cross_edges: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Edge-count adjacency, suitable for a Mermaid diagram.

    Return shape:

    .. code-block:: python

        {
          "nodes": ["svc-a", "svc-b", "svc-c"],
          "edges": [
            {"from": "svc-a", "to": "svc-b", "count": 3},
            {"from": "svc-a", "to": "svc-c", "count": 1},
          ],
        }

    Nodes are the union of ``from_service`` and ``to_service`` across
    all cross-service edges — services with no inter-service traffic
    do NOT appear in the topology (they're still in ``services``,
    just not in the diagram).  This keeps the diagram readable: an
    isolated service is zero signal for architecture analysis.
    """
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


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #


def _overall_verdict(summaries: List[ServiceSummary]) -> str:
    """Collapse per-service log verdicts into one project-wide call.

    Worst wins: a single ``fail`` makes the whole mesh ``fail``.
    Important for CI gating a monorepo-of-services where the pipeline
    builds the full workspace — "mesh overall log verdict" is the
    single bit that decides merge / no-merge.
    """
    verdict = "pass"
    for s in summaries:
        if s.log_verdict == "fail":
            return "fail"
        if s.log_verdict == "warn":
            verdict = "warn"
    return verdict


def mesh_report(graph: Graph) -> Dict[str, Any]:
    """Top-level view used by the ``mesh`` MCP tool.

    Returns a dict with:

    * ``is_mesh`` — ``True`` when at least one real service is
      present.  A single-repo scan (every node ``<untagged>``) gets
      ``False`` so clients can degrade gracefully.
    * ``services_count`` — int.
    * ``services`` — list of :class:`ServiceSummary` dicts, sorted
      by name.
    * ``cross_service_edges`` — list of inter-service ``calls_http``
      edges.  Possibly empty.
    * ``dangling_http_calls`` — list of unmatched frontend call
      sites (= API drift candidates).  Possibly empty.
    * ``topology`` — ``{"nodes": [...], "edges": [...]}`` for a
      Mermaid-friendly diagram of inter-service traffic.
    * ``overall_log_verdict`` — ``pass`` / ``warn`` / ``fail``,
      worst-case across services.
    """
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
