"""Orientation tools: about, recall, anticipate, repo summary, skeletons, survey, links, streams."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Dict, List

from evariste_core.mcp.constants import PROTOCOL_VERSION, SERVER_NAME, SERVER_VERSION
from evariste_core.mcp.context import Context
from evariste_core.mcp.graph_ops import format_observed_params, incoming_edges
from evariste_core.mcp.tools.navigation import (
    tool_callees,
    tool_callers,
    tool_impact,
    tool_neighbors,
)
from evariste_core.mcp.tools.runtime import (
    tool_get_run,
    tool_hot_paths,
    tool_list_runs,
    tool_recent_events,
)
from evariste_core.graph.model import current_graph, strip_repo
from evariste_core.scanner.engine import Node


def tool_anticipate(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Where a new symbol would land, from the parent's child histogram."""
    del ctx
    from evariste_core.graph.placement import anticipate
    file = str(args.get("file") or "").strip()
    name = str(args.get("name") or "").strip()
    if not file or not name:
        raise ValueError("anticipate requires 'file' and 'name'")
    kind = args.get("kind")
    return anticipate(
        current_graph(),
        file=file,
        name=name,
        kind=str(kind) if kind else None,
    )


def _gps_brief() -> Dict[str, str]:
    from evariste_core.agent.gps import gps_brief
    return gps_brief()


def tool_about(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    kinds: Dict[str, int] = defaultdict(int)
    for n in current_graph().nodes.values():
        kinds[n.kind] += 1
    edge_kinds: Dict[str, int] = defaultdict(int)
    for e in current_graph().edges:
        edge_kinds[e.kind] += 1
    # Petit poucet: pre-computed label index (Phase 1, auto-derived).
    try:
        from evariste_core.scanner.engine import current_annotations as _ann
        ann_index = _ann()
    except Exception:   # pragma: no cover — degenerate install
        ann_index = {}
    bookmark_counts: Dict[str, int] = defaultdict(int)
    bookmark_total = 0
    for anns in ann_index.values():
        for a in anns:
            bookmark_counts[a.label] += 1
            bookmark_total += 1
    # Edge-side bookmarks.
    try:
        from evariste_core.scanner.engine import current_edge_annotations as _edge_ann
        edge_ann_index = _edge_ann()
    except Exception:   # pragma: no cover — degenerate install
        edge_ann_index = {}
    edge_bookmark_counts: Dict[str, int] = defaultdict(int)
    edge_bookmark_total = 0
    for anns in edge_ann_index.values():
        for a in anns:
            edge_bookmark_counts[a.label] += 1
            edge_bookmark_total += 1
    return {
        "server": SERVER_NAME,
        "version": SERVER_VERSION,
        "protocol": PROTOCOL_VERSION,
        "scanned_path": ctx.source_path,
        "connected_to": ctx.server_url,
        "nodes": {"total": len(current_graph().nodes), "by_kind": dict(kinds)},
        "edges": {"total": len(current_graph().edges), "by_kind": dict(edge_kinds)},
        # ``bookmarks`` is the petit-poucet trail — auto-derived labels the agent gets *for free* without.
        "bookmarks": {
            "total": bookmark_total,
            "by_label": dict(sorted(bookmark_counts.items())),
        },
        # Edge-side counterpart.
        "edge_bookmarks": {
            "total": edge_bookmark_total,
            "by_label": dict(sorted(edge_bookmark_counts.items())),
        },
        "runtime_available": (
            ctx.server_url is not None
            or ctx.events_store is not None
        ),
        **_repo_fields(),
        "built_with": getattr(current_graph(), "built_with", None),
        # True when this process built the graph, or the snapshot predates the version stamp.
        "version_match": getattr(current_graph(), "built_with", None) in (None, SERVER_VERSION),
        "scan_warnings": list(current_graph().warnings),
        "gps": _gps_brief(),
        "tooling_hint": (
            "GPS: recall (the map — call first), then inspect/trace. "
            "brief, seek, excerpt, anticipate, pinpoint, mismatch, "
            "surface, dust, streams, annotate. Do not grep the repo."
        ),
    }


def tool_recall(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """GPS first move: compact ranked nodes for the user intent."""
    from evariste_core.agent.recall import format_recall_card, recall

    query = str(args.get("query") or "").strip()
    limit = args.get("limit")
    try:
        cap = int(limit) if limit is not None else 24
    except (TypeError, ValueError):
        cap = 24
    cap = max(1, min(cap, 32))
    try:
        budget = int(args.get("budget") or 8000)
    except (TypeError, ValueError):
        budget = 8000
    budget = max(1500, min(budget, 20000))
    graph = current_graph()
    hg = None
    try:
        from evariste_core.analysis.diffusion import RuntimeHypergraph
        if ctx.store is not None:
            row = (
                ctx.store.diffusion.get_state(ctx.tenant_id, ctx.stream)
                if ctx.tenant_id is not None
                else ctx.store.diffusion.get_state(ctx.stream)
            )
            if row is not None:
                hg = RuntimeHypergraph.from_state(row.to_dict())
        elif ctx.source_path:
            from evariste_core.graph.knowledge import local_knowledge_store
            local_ks = local_knowledge_store(ctx.source_path)
            if local_ks is not None:
                saved_hg = local_ks.load_hypergraph(stream=ctx.stream)
                if saved_hg:
                    hg = RuntimeHypergraph.from_state(saved_hg)
        if ctx.events_store is not None:
            evs = (
                ctx.events_store.events(ctx.tenant_id)
                if ctx.tenant_id is not None
                else ctx.events_store.events()
            )
            if evs:
                hg = hg or RuntimeHypergraph()
                hg.ingest_events(evs, graph=graph)
    except Exception:
        hg = None

    payload = recall(
        query,
        graph=graph,
        limit=cap,
        hypergraph=hg,
        tenant_id=ctx.tenant_id,
        stream=ctx.stream,
        snapshot_version=ctx.snapshot_version,
        store=ctx.store,
        record_episode=True,
    )
    shown_blocks: List[Dict[str, Any]] = []
    card = format_recall_card(payload, max_hits=cap, budget=budget, shown_out=shown_blocks)
    ctx.seed_shown(shown_blocks)
    return {
        "gps": True,
        "query": payload.get("query") or query,
        "count": len(payload.get("map") or []),
        "verified": int(payload.get("verified") or 0),
        "cost": payload.get("plan") or {},
        "change_map": card,
    }


def _repo_fields() -> Dict[str, Any]:
    from evariste_core.graph.placement import repo_report
    report = repo_report(current_graph())
    return {
        "repos": report["repos"],
        "repo_census": report["repo_census"],
    }


def tool_repo_summary(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Cheapest orientation primitive — sub-500-token aerial view."""
    pkgs: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"modules": 0, "functions": 0, "classes": 0}
    )
    pattern_counts: Dict[str, int] = defaultdict(int)
    label_total = 0
    label_have = 0

    for n in current_graph().nodes.values():
        if not n.file:
            continue
        # Peel the ``{repo}::`` prefix off before extracting the top level package name.
        _repo, _qname = strip_repo(n.id) if n.id else (None, "")
        top = _qname.split(".", 1)[0] if _qname else ""
        if not top:
            continue
        if n.kind == "module":
            pkgs[top]["modules"] += 1
            label_total += 1
            if getattr(n, "role", None):
                label_have += 1
        elif n.kind == "class":
            pkgs[top]["classes"] += 1
        elif n.kind in ("function", "endpoint"):
            pkgs[top]["functions"] += 1
        for tag in (n.pattern or []):
            pattern_counts[tag] += 1

    hubs: List[Dict[str, Any]] = []
    for n in current_graph().nodes.values():
        if n.kind not in ("function", "endpoint", "class"):
            continue
        if not n.file:
            continue
        n_callers = len(incoming_edges(n.id, kinds=("call",)))
        if n_callers == 0:
            continue
        hubs.append({"id": n.id, "callers": n_callers,
                     "kind": n.kind, "file": n.file, "line": n.line})
    hubs.sort(key=lambda h: -h["callers"])
    hubs = hubs[:10]

    n_endpoints = sum(1 for n in current_graph().nodes.values() if n.kind == "endpoint")
    n_modules = sum(1 for n in current_graph().nodes.values() if n.kind == "module" and n.file)
    n_classes = sum(1 for n in current_graph().nodes.values() if n.kind == "class")
    n_functions = sum(
        1 for n in current_graph().nodes.values()
        if n.kind in ("function", "endpoint")
    )

    # Crude but useful cost estimate: each public function/class adds ~30 tokens to a full skeleton (signature.
    skeleton_tokens = n_modules * 5 + n_classes * 30 + n_functions * 30

    out: Dict[str, Any] = {
        "totals": {
            "modules": n_modules,
            "classes": n_classes,
            "functions": n_functions,
            "endpoints": n_endpoints,
            "edges": len(current_graph().edges),
        },
        "packages": [
            {"name": k, **v}
            for k, v in sorted(pkgs.items(), key=lambda kv: -kv[1]["modules"])
        ],
        "hubs": hubs,
        "patterns": dict(sorted(pattern_counts.items(),
                                key=lambda kv: -kv[1])),
        "label_coverage": {
            "modules": label_total,
            "labeled": label_have,
        },
        "skeleton_estimate": {
            "approx_tokens": skeleton_tokens,
            "advice": (
                "use lens(prefix=…)"
                if skeleton_tokens > 5000
                else "atlas is affordable here"
            ),
        },
    }
    repo_counts: Dict[str, int] = defaultdict(int)
    for n in current_graph().nodes.values():
        if getattr(n, "repo", None):
            repo_counts[n.repo] += 1
    if repo_counts:
        out["repos"] = [
            {"name": k, "nodes": v}
            for k, v in sorted(repo_counts.items())
        ]
    pairs: List[Dict[str, Any]] = []
    for e in current_graph().edges:
        if e.kind != "calls_http":
            continue
        src = current_graph().nodes.get(e.source)
        dst = current_graph().nodes.get(e.target)
        pairs.append({
            "from": e.source,
            "from_repo": getattr(src, "repo", None) if src else None,
            "to": e.target,
            "to_repo": getattr(dst, "repo", None) if dst else None,
            "route": dst.route if dst else None,
            "call_lines": list(e.call_lines),
        })
    if pairs:
        out["front_to_back_count"] = len(pairs)
        out["front_to_back"] = pairs[:40]
    if ctx.events_store is not None:
        if ctx.tenant_id is not None and hasattr(ctx.events_store, "tenant_stats"):
            st = ctx.events_store.tenant_stats(ctx.tenant_id)
        else:
            st = ctx.events_store.workspace_stats()
        if st:
            out["live_trace"] = {
                "buffered_events": st["events"],
                "buffered_runs": st["runs"],
                "last_push_ms_ago": (
                    max(0, int(time.time() * 1000) - st["last_write_ms"])
                    if st.get("last_write_ms")
                    else None
                ),
            }
    return out


def tool_module_skeleton(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Scoped skeleton — required ``prefix``, otherwise identical to ``project_skeleton``."""
    prefix = args.get("prefix")
    if not prefix:
        # Mirror the JSON-RPC convention: surface a structured error
        # rather than raising — easier to act on at the agent layer.
        return {"error": "module_skeleton requires a 'prefix' argument"}
    forwarded = {"scope": prefix}
    if "include_private" in args:
        forwarded["include_private"] = args["include_private"]
    if "include_globals" in args:
        forwarded["include_globals"] = args["include_globals"]
    return tool_project_skeleton(forwarded, ctx)


def tool_project_skeleton(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Return the project's API surface in one shot: per-module list of classes (with bases + docstring + methods) and."""
    scope_filter = args.get("scope")  # e.g. "sim_search.transforms" → only that subtree
    include_private = bool(args.get("include_private", False))
    include_globals = bool(args.get("include_globals", False))

    # Group nodes by their module.
    by_module: Dict[str, Dict[str, List[Node]]] = defaultdict(
        lambda: {"classes": [], "functions": [], "globals": []}
    )
    module_nodes: Dict[str, Node] = {}
    # Map class qname → list of method nodes for nested rendering.
    methods_by_class: Dict[str, List[Node]] = defaultdict(list)

    for n in current_graph().nodes.values():
        if n.kind == "module":
            if not n.file:  # external/imported-only modules: skip
                continue
            if scope_filter and not (n.id == scope_filter
                                     or n.id.startswith(scope_filter + ".")):
                continue
            module_nodes[n.id] = n
            by_module[n.id]  # touch to register

    for n in current_graph().nodes.values():
        if n.kind in ("module",):
            continue
        if not n.file:
            continue
        if scope_filter and not (n.id.startswith(scope_filter + ".")
                                 or n.id == scope_filter):
            continue
        if not include_private and (n.label or "").startswith("_") \
                and not (n.label or "").startswith("__"):
            continue
        # Determine owning module: walk parent chain until we hit a module
        # qname (or fall back to splitting the qname).
        mod_id = n.id.rsplit(".", 1)[0] if n.parent is None else n.parent
        # If the parent is a class (i.e. n is a method), record under the
        # class and find the *real* module further up.
        parent_node = current_graph().nodes.get(n.parent or "")
        if parent_node is not None and parent_node.kind == "class":
            methods_by_class[parent_node.id].append(n)
            continue
        # Walk up until we hit a module.
        cur = parent_node
        while cur is not None and cur.kind != "module":
            cur = current_graph().nodes.get(cur.parent or "")
        if cur is None:
            continue
        mod_id = cur.id
        if mod_id not in by_module:
            continue
        if n.kind == "class":
            by_module[mod_id]["classes"].append(n)
        elif n.kind in ("function", "endpoint"):
            by_module[mod_id]["functions"].append(n)
        elif n.kind == "global":
            by_module[mod_id]["globals"].append(n)

    # Render compact text.
    def _by_line(nodes: List[Node]) -> List[Node]:
        return sorted(nodes, key=lambda x: (x.line or 0, x.label or ""))

    _, in_calls, _, _ = current_graph().adjacency()

    def _caller_tag(nid: str) -> str:
        c = len(in_calls.get(nid, ()))
        return f"  [callers: {c}]" if c else ""

    def _append_meta(node: Optional[Node], indent: str, *, cap: int = 0) -> None:
        if not node:
            return
        if role := getattr(node, "role", None):
            lines.append(f"{indent}⟶ {role}")
        if node.docstring:
            doc = node.docstring[:cap] + "…" if cap and len(node.docstring) > cap else node.docstring
            lines.append(f"{indent}> {doc}")

    lines: List[str] = []
    n_modules = n_classes = n_functions = 0
    for mod_id in sorted(by_module):
        bucket = by_module[mod_id]
        if not (bucket["classes"] or bucket["functions"] or (include_globals and bucket["globals"])):
            continue
        n_modules += 1
        mod_node = module_nodes.get(mod_id)
        header = f"### {mod_id}"
        if mod_node and mod_node.file:
            header += f"  ({mod_node.file})"
        if mod_node and mod_node.pattern:
            header += f"  [pattern: {', '.join(mod_node.pattern)}]"
        lines.append(header)
        _append_meta(mod_node, "  ")

        for c in _by_line(bucket["classes"]):
            n_classes += 1
            pat = f"  [pattern: {', '.join(c.pattern)}]" if c.pattern else ""
            lines.append(f"  class {c.label}{c.signature or ''}  L{c.line}{_caller_tag(c.id)}{pat}")
            _append_meta(c, "    ")
            for m in _by_line(methods_by_class.get(c.id, [])):
                if not include_private and m.label.startswith("_") and not m.label.startswith("__"):
                    continue
                lines.append(f"    def {m.label}{m.signature or '()'}  L{m.line}{_caller_tag(m.id)}")
                if m.docstring:
                    doc = m.docstring[:120] + ("…" if len(m.docstring) > 120 else "")
                    lines.append(f"      > {doc}")
        for f in _by_line(bucket["functions"]):
            n_functions += 1
            route = f"  @{f.route}" if f.kind == "endpoint" and f.route else ""
            lines.append(f"  def {f.label}{f.signature or '()'}  L{f.line}{route}{_caller_tag(f.id)}")
            if f.docstring:
                lines.append(f"    > {f.docstring}")
            lines.extend(format_observed_params(f))
        if include_globals:
            lines.extend(
                f"  {g.label}{f': {g.annotation}' if g.annotation else ''}  L{g.line}"
                for g in _by_line(bucket["globals"])
            )
        lines.append("")

    body = "\n".join(lines).rstrip()
    return {
        "scope": scope_filter or "(all)",
        "include_private": include_private,
        "include_globals": include_globals,
        "summary": {
            "modules": n_modules,
            "classes": n_classes,
            "functions": n_functions,
            "bytes": len(body),
        },
        "skeleton": body,
    }


# ---- composite tools (condensed MCP list; legacy names still dispatch) ---- #


def tool_survey(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """``mode=overview`` (compass); ``package`` + ``prefix`` (lens); ``full`` (atlas)."""
    mode = (args.get("mode") or args.get("level") or "overview").lower()
    if mode in ("overview", "compass", "map"):
        return tool_repo_summary({}, ctx)
    if mode in ("package", "lens", "module"):
        prefix = args.get("prefix") or args.get("scope")
        if not prefix:
            raise ValueError("survey with mode=package requires prefix")
        return tool_module_skeleton({
            "prefix": prefix,
            "include_private": args.get("include_private", False),
            "include_globals": args.get("include_globals", False),
        }, ctx)
    if mode in ("full", "atlas", "project"):
        return tool_project_skeleton({
            "scope": args.get("scope") or args.get("prefix"),
            "include_private": args.get("include_private", False),
            "include_globals": args.get("include_globals", False),
        }, ctx)
    raise ValueError(
        f"survey.mode must be overview | package | full (got {mode!r})")


def tool_links(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    # ``direction`` is accepted as a synonym for ``mode`` to match the natural phrasing.
    mode = (args.get("mode") or args.get("direction") or "callers").lower()
    if mode in ("callers", "inflow"):
        sub = {k: args[k] for k in ("id", "limit") if k in args}
        return tool_callers(sub, ctx)
    if mode in ("callees", "outflow"):
        sub = {k: args[k] for k in ("id", "limit") if k in args}
        return tool_callees(sub, ctx)
    if mode in ("neighbors", "orbit", "neighbourhood", "neighborhood"):
        sub = {k: args[k] for k in (
            "id", "depth", "direction", "kinds", "limit") if k in args}
        return tool_neighbors(sub, ctx)
    if mode in ("impact", "ripple"):
        sub = {k: args[k] for k in ("id", "depth", "limit") if k in args}
        return tool_impact(sub, ctx)
    raise ValueError(
        f"links.mode must be callers | callees | neighbors | impact "
        f"(got {mode!r})")


def tool_streams(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    kind = (args.get("kind") or "pulse").lower()
    if kind in ("pulse", "tail", "recent", "recent_events"):
        sub = {k: args[k] for k in ("limit",) if k in args}
        return tool_recent_events(sub, ctx)
    if kind in ("runs", "timeline", "list_runs"):
        sub = {k: args[k] for k in ("limit",) if k in args}
        return tool_list_runs(sub, ctx)
    if kind in ("playback", "run", "detail", "get_run"):
        sub = {k: args[k] for k in ("run_id",) if k in args}
        return tool_get_run(sub, ctx)
    if kind in ("currents", "hot", "hot_paths"):
        sub = {k: args[k] for k in ("limit",) if k in args}
        return tool_hot_paths(sub, ctx)
    raise ValueError(
        f"streams.kind must be pulse | runs | playback | currents "
        f"(got {kind!r})")
