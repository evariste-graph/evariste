"""The tool table: schemas, handlers, LLM-visible subset, aliases and legacy names."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from evariste_core.mcp.context import Context
from evariste_core.mcp.menu import MENU_TOOLS, menu_line
from evariste_core.mcp.tools.analysis import (
    tool_arg_discrepancies, tool_audit, tool_audit_flow, tool_change_pack,
    tool_contract_diff, tool_contracts, tool_inventory, tool_logs,
    tool_mesh, tool_react_hooks,
)
from evariste_core.mcp.tools.annotations import tool_annotate, tool_flag
from evariste_core.mcp.tools.navigation import (
    tool_dead_code, tool_find_call_sites, tool_get_call_sites,
    tool_get_source, tool_list_endpoints,
)
from evariste_core.mcp.tools.orientation import (
    tool_about, tool_anticipate, tool_links, tool_recall, tool_streams, tool_survey,
)
from evariste_core.mcp.tools.search import tool_get_node, tool_seek
from evariste_core.mcp.tools.workspace import tool_workspace_apply, tool_workspace_plan

LEGACY_TOOL_REMAP: Dict[str, tuple[str, Dict[str, Any]]] = {
    "compass": ("survey", {"mode": "overview"}),
    "repo_summary": ("survey", {"mode": "overview"}),
    "lens": ("survey", {"mode": "package"}),
    "module_skeleton": ("survey", {"mode": "package"}),
    "atlas": ("survey", {"mode": "full"}),
    "project_skeleton": ("survey", {"mode": "full"}),
    "callers": ("links", {"mode": "callers"}),
    "inflow": ("links", {"mode": "callers"}),
    "callees": ("links", {"mode": "callees"}),
    "outflow": ("links", {"mode": "callees"}),
    "neighbors": ("links", {"mode": "neighbors"}),
    "orbit": ("links", {"mode": "neighbors"}),
    "impact": ("links", {"mode": "impact"}),
    "ripple": ("links", {"mode": "impact"}),
    "list_runs": ("streams", {"kind": "runs"}),
    "timeline": ("streams", {"kind": "runs"}),
    "get_run": ("streams", {"kind": "playback"}),
    "playback": ("streams", {"kind": "playback"}),
    "recent_events": ("streams", {"kind": "pulse"}),
    "pulse": ("streams", {"kind": "pulse"}),
    "hot_paths": ("streams", {"kind": "currents"}),
    "currents": ("streams", {"kind": "currents"}),
}


def coerce_legacy_tool_call(
    name: Optional[str],
    args: Optional[Dict[str, Any]],
) -> tuple[str, Dict[str, Any]]:
    n = name or ""
    a = dict(args or {})
    hit = LEGACY_TOOL_REMAP.get(n)
    if hit is None:
        return n, a
    new_name, defaults = hit
    return new_name, {**defaults, **a}


@dataclass
class Tool:
    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable[[Dict[str, Any], Context], Dict[str, Any]]


def _prop(typ: str, desc: str, **extra: Any) -> Dict[str, Any]:
    """Build a JSON-Schema property entry."""
    return {"type": typ, "description": desc, **extra}


def _tool(
    name: str,
    handler: Callable[[Dict[str, Any], Context], Dict[str, Any]],
    desc: str = "",
    props: Optional[Dict[str, Any]] = None,
    required: Sequence[str] = (),
) -> Tool:
    schema: Dict[str, Any] = {"type": "object", "properties": props or {}}
    if required:
        schema["required"] = list(required)
    schema["additionalProperties"] = False
    return Tool(name=name, description=desc, input_schema=schema, handler=handler)


LLM_TOOL_NAMES: frozenset = frozenset({
    "recall", "seek", "inspect", "excerpt", "trace", "links", "pinpoint",
    "contracts", "react_hooks", "mismatch", "anticipate", "flag",
})
LLM_DESC_CAP = 1000
LLM_RESULT_CAP = 2000
LLM_RESULT_CAPS: Dict[str, int] = {
    "excerpt": 16000, "trace": 8000, "contracts": 8000, "links": 6000,
}

TOOLS: List[Tool] = [
    _tool("recall", tool_recall, props={
        "query": _prop("string", "The user task or intent, not a regex."),
        "limit": _prop("integer", "Max hits (default 24, cap 32)."),
        "budget": _prop("integer", "Max characters of the card (default 8000). Code blocks drop first, then places."),
    }, required=["query"]),
    _tool("brief", tool_about, "The map legend: graph size, bookmarks, GPS rule. Call once on an unfamiliar connection, then recall."),
    _tool("seek", tool_seek, props={
        "query": _prop("string", "Free-text query. Tokens are matched against every searchable field; identifiers are split on camelCase and underscores so ``configurable`` finds ``configurable_window`` too."),
        "kind": _prop("string", "Restrict to a kind.", enum=["function", "class", "module", "endpoint", "global"]),
        "limit": _prop("integer", "Maximum results to return (default 8)."),
    }, required=["query"]),
    _tool("mismatch", tool_arg_discrepancies,
          "Surface call-site inconsistencies: unused defaults, Literal annotation violations, and single-value parameters. Optional ``scope`` restricts to a qname prefix.",
          props={"scope": _prop("string", "Restrict to qnames starting with this prefix.")}),
    _tool("inspect", tool_get_node, props={
        "id": _prop("string", "Fully-qualified id, e.g. 'app.auth.validate_token'."),
    }, required=["id"]),
    _tool("annotate", tool_annotate, props={
        "id": _prop("string", "Fully-qualified node id from seek / inspect. In edge mode this is the edge's source node."),
        "label": _prop("string", "Tag, lowercase + digits + underscores."),
        "notes": _prop("string", "Free-form explanation (≤1 KB)."),
        "confidence": _prop("number", "0.0–1.0; default 1.0 (certain)."),
        "target": _prop("string", "Edge mode: target node id. Must be set together with edge_kind."),
        "edge_kind": _prop("string", "Edge mode: one of call | contains | reads | writes | calls_http."),
    }, required=["id", "label"]),
    _tool("trace", tool_find_call_sites, props={
        "id": _prop("string", "Fully-qualified target id."),
        "context_before": _prop("integer", "Lines of context before each site (0-5)."),
        "context_after": _prop("integer", "Lines of context after each site (0-5)."),
        "include_caller": _prop("boolean", "Add the calling symbol's id to every site (always added when a snippet is missing)."),
    }, required=["id"]),
    _tool("surface", tool_list_endpoints,
          "Every externally-callable HTTP route detected in the codebase, plus **called_from** frontend functions across Python, Java, and TypeScript/JavaScript."),
    _tool("dust", tool_dead_code,
          "Heuristic: code paths with no observed dependents — candidates for cleanup.",
          props={"limit": _prop("integer", "Maximum candidates to return.")}),
    _tool("react_hooks", tool_react_hooks, props={
        "limit": _prop("integer", "Maximum findings to return."),
        "scope": _prop("string", "Node-id prefix or file path fragment."),
    }),
    _tool("logs", tool_logs,
          "Project-wide log-coverage report: swallowed except blocks, silent HTTP endpoints, and silent long functions.",
          props={
              "scope": _prop("string", "Restrict to qnames starting with this prefix."),
              "strict": _prop("boolean", "Drop ``info``-severity gaps (default false)."),
              "limit": _prop("integer", "Cap on returned ``gaps`` entries (summary is complete)."),
          }),
    _tool("workspace_plan", tool_workspace_plan,
          "Dry-run: inspect N repos, propose a cross-repo branch (``evariste/<slug>/<ts>``), and inventory mock-DB migrations.",
          props={
              "repos": {"description": "{name: path} dict or [{name, path}, ...] list of repos to coordinate."},
              "slug": _prop("string", "Short label; becomes the branch segment (``evariste/<slug>/<ts>``)."),
          }, required=["repos", "slug"]),
    _tool("workspace_apply", tool_workspace_apply,
          "Create / check out the planned branch in every repo (skips dirty trees and forbidden branch prefixes).",
          props={"plan": _prop("object", "Output of ``workspace_plan``.")}, required=["plan"]),
    _tool("change_pack", tool_change_pack,
          "Plan-only context bundle composing ``mesh`` + ``inventory`` + ``contracts`` plus the caller's ``goal``.",
          props={
              "goal": _prop("string", "Short English description of the intended change."),
              "scope": _prop("string", "Qname prefix for multi-repo scans; forwarded to mesh + contracts."),
          }, required=["goal"]),
    _tool("inventory", tool_inventory,
          "Project-wide inventory: DB tables, env vars, env drift, and third-party integrations (local-mode only)."),
    _tool("contracts", tool_contracts, props={
        "scope": _prop("string", "Qname-prefix filter; typically ``'{repo}::'`` for one service."),
        "title": _prop("string", "Overrides ``info.title`` in the emitted spec."),
        "version": _prop("string", "Overrides ``info.version`` in the emitted spec."),
    }),
    _tool("contract_diff", tool_contract_diff,
          "Diff a baseline OpenAPI spec against the current graph and classify changes as breaking, warning, or safe.",
          props={
              "baseline": _prop("object", "Prior OpenAPI document to compare against (dict)."),
              "scope": _prop("string", "Forwarded to the current-graph emit so the slice matches."),
              "include_safe": _prop("boolean", "Keep safe/additive changes in the response (default true)."),
          }, required=["baseline"]),
    _tool("mesh", tool_mesh,
          "Microservice mesh view over a multi-repo scan: per-service counts, log verdicts, cross-service HTTP edges, and API drift."),
    _tool("audit", tool_audit,
          "One-shot single-file audit: inventory, fan-in/out, docstring coverage, error-handling counts, code smells, and score/grade.",
          props={
              "path": _prop("string", "Absolute path to the file. Used when the MCP server can read the file (local-mode). Ignored if ``source`` is provided."),
              "source": _prop("string", "File contents as a string. Use this when calling through the cloud bridge — the gateway has no access to your local filesystem."),
              "filename": _prop("string", "Display filename (e.g. 'engine.py'). Used in the returned report when ``source`` is provided. Defaults to basename of ``path`` or 'snippet.py'."),
          }),
    _tool("anticipate", tool_anticipate, props={
        "file": _prop("string", "Repo-relative path, e.g. 'src/app.py'."),
        "name": _prop("string", "Symbol name to add."),
        "kind": _prop("string", "Optional override: function, class, module, endpoint, global. Omit to use the parent's child histogram."),
    }, required=["file", "name"]),
    _tool("excerpt", tool_get_source, props={
        "id": _prop("string", "Single fully-qualified symbol id."),
        "ids": _prop("array", "Batch of up to 12 fully-qualified symbol ids to fetch in one tool round.", items={"type": "string"}),
        "start_line": _prop("integer", "Optional first line to return (for slicing large components/functions)."),
        "end_line": _prop("integer", "Optional last line to return (for slicing large components/functions)."),
        "full": _prop("boolean", "If false, return an AST-compressed skeleton (signatures, types, calls, returns). Default true returns exact raw lines for editing."),
        "skeleton": _prop("boolean", "Alias for full=false: return a compact AST skeleton instead of the full body."),
        "force": _prop("boolean", "If true, bypass session deduplication and re-send the source even if already shown."),
        "strip_docstring": _prop("boolean", "If true, drop the leading docstring from the returned source. Useful to save tokens when only the signature + body matter."),
    }),
    _tool("pinpoint", tool_get_call_sites,
          "For a known caller→callee pair, return the precise sites with file, line, and snippet.",
          props={"source": _prop("string", "Caller id."), "target": _prop("string", "Callee id.")},
          required=["source", "target"]),
    _tool("streams", tool_streams,
          "Runtime data (tracing or MCP auto-trace). **kind** ``pulse`` (tail), ``runs``, ``playback`` (**run_id**), ``currents`` (hot paths).",
          props={
              "kind": _prop("string", "pulse | runs | playback | currents", enum=["pulse", "runs", "playback", "currents"]),
              "limit": _prop("integer", "pulse / runs / currents."),
              "run_id": _prop("integer", "Required when kind=playback."),
          }, required=["kind"]),
    _tool("flag", tool_flag, props={
        "kind": _prop("string", "What kind of gap.", enum=["missing_node", "missing_edge", "wrong_link", "stale_graph", "tool_gap", "wrong_answer", "other"]),
        "subject": _prop("string", "Node id, route, file or symbol concerned."),
        "detail": _prop("string", "What you expected vs what the graph gave."),
        "tool": _prop("string", "The Évariste tool that fell short, if any."),
    }, required=["kind", "subject"]),
    _tool("audit_flow", tool_audit_flow,
          "Audit template over the graph (orm_api_db_front): UI → fetch → route → handler → ORM model chains and breaks.",
          props={
              "template": _prop("string", "Audit template.", enum=["orm_api_db_front"]),
              "scope": _prop("string", "Node-id prefix ('api::') or route path prefix ('/orders')."),
              "limit": _prop("integer", "Max chains (default 40)."),
          }),
    _tool("links", tool_links,
          "Graph links around one symbol: callers, callees, n-hop neighbors, or upstream impact.",
          props={
              "mode": _prop("string", "callers | callees | neighbors | impact", enum=["callers", "callees", "neighbors", "impact"]),
              "id": _prop("string", "Centre symbol."),
              "limit": _prop("integer", "Cap (meaning depends on mode)."),
              "depth": _prop("integer", "Neighbors: hops. Impact: max depth."),
              "direction": _prop("string", "neighbors only.", enum=["out", "in", "both"]),
              "kinds": _prop("array", "neighbors: edge kinds (default ['call']).",
                             items={"type": "string", "enum": ["call", "contains", "reads", "writes", "calls_http"]}),
          }, required=["mode", "id"]),
]

_INTERNAL_TOOLS: List[Tool] = [
    _tool("survey", tool_survey,
          "Internal — reached only via legacy aliases (compass / lens / atlas / repo_summary / module_skeleton / project_skeleton). Prefer ``brief`` for new code.",
          props={
              "mode": _prop("string", "overview | package | full", enum=["overview", "package", "full"]),
              "prefix": _prop("string", "Required when mode=package."),
              "scope": _prop("string", "Optional prefix when mode=full."),
              "include_private": _prop("boolean", "Underscore names (default false)."),
              "include_globals": _prop("boolean", "Module globals (default false)."),
          }, required=["mode"]),
]

TOOL_INDEX: Dict[str, Tool] = {t.name: t for t in TOOLS + _INTERNAL_TOOLS}
for _t in TOOLS:
    if _t.name in MENU_TOOLS:
        _t.description = menu_line(_t.name)


def listed_tools() -> List[Tool]:
    """What ``tools/list`` advertises: the menu, in menu order."""
    if os.environ.get("EVARISTE_TOOLS", "").strip().lower() == "all":
        return list(TOOLS)
    return [TOOL_INDEX[n] for n in MENU_TOOLS if n in TOOL_INDEX]


TOOL_ALIASES: Dict[str, str] = {
    "about": "brief",
    "search_symbols": "seek",
    "arg_discrepancies": "mismatch",
    "get_node": "inspect",
    "find_call_sites": "trace",
    "list_endpoints": "surface",
    "dead_code": "dust",
    "get_source": "excerpt",
    "get_call_sites": "pinpoint",
}
