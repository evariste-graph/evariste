"""The tool table: schemas, handlers, LLM-visible subset, aliases and legacy names."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from evariste.mcp.context import Context
from evariste.mcp.menu import MENU_TOOLS, menu_line
from evariste.mcp.tools.analysis import (
    tool_arg_discrepancies,
    tool_audit,
    tool_audit_flow,
    tool_change_pack,
    tool_contract_diff,
    tool_contracts,
    tool_inventory,
    tool_logs,
    tool_mesh,
    tool_react_hooks,
)
from evariste.mcp.tools.annotations import tool_annotate, tool_flag
from evariste.mcp.tools.navigation import (
    tool_dead_code,
    tool_find_call_sites,
    tool_get_call_sites,
    tool_get_source,
    tool_list_endpoints,
)
from evariste.mcp.tools.orientation import (
    tool_about,
    tool_anticipate,
    tool_links,
    tool_recall,
    tool_streams,
    tool_survey,
)
from evariste.mcp.tools.search import tool_get_node, tool_seek
from evariste.mcp.tools.workspace import tool_workspace_apply, tool_workspace_plan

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
    """Tiny helper to keep the JSON-Schema definitions readable."""
    out = {"type": typ, "description": desc}
    out.update(extra)
    return out


# What a BYOK LLM is allowed to see. Cursor MCP still lists every
# tool; the API / ask / agent-turn path gets the coding loop only:
# find (recall, seek), look (inspect, excerpt), follow (trace, links,
# pinpoint), check (contracts, react_hooks, mismatch), place
# (anticipate), report (flag). The schemas sit before the cache
# breakpoint, so after the first round they bill at the cache rate.
LLM_TOOL_NAMES: frozenset = frozenset({
    "recall", "seek", "inspect", "excerpt", "trace", "links", "pinpoint",
    "contracts", "react_hooks", "mismatch", "anticipate", "flag",
})
# Anthropic's tool description cap is 1024. chat.py already truncated
# to 1000; the gateway used to send 8000 and blow the customer bill.
LLM_DESC_CAP = 1000
# Tool *results* billed on the next turn. Most answers are a few ids;
# a symbol's source, its call sites or a spec slice need room, or the
# model falls back to reading the whole file.
LLM_RESULT_CAP = 2000
LLM_RESULT_CAPS: Dict[str, int] = {
    "excerpt": 16000,
    "trace": 8000,
    "contracts": 8000,
    "links": 6000,
}

# Public tool vocabulary — condensed ``tools/list``; legacy names on
# ``tools/call`` route through :data:`LEGACY_TOOL_REMAP` + :data:`TOOL_ALIASES`.
TOOLS: List[Tool] = [
    Tool(
        name="recall",
        description=(
            "GPS first move. Évariste already ran the map — pass the user "
            "task, get ranked ids. Call this before Grep or Read. Then "
            "inspect/trace those ids. Do not dump files."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": _prop("string", "The user task or intent, not a regex."),
                "limit": _prop("integer", "Max hits (default 24, cap 32)."),
                "budget": _prop("integer", "Max characters of the card (default 8000). "
                                "Code blocks drop first, then places."),
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=tool_recall,
    ),
    Tool(
        name="brief",
        description=(
            "The map legend: graph size, bookmarks, GPS rule. "
            "Call once on an unfamiliar connection, then recall."
        ),
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        handler=tool_about,
    ),
    Tool(
        name="seek",
        description=(
            "GPS search when recall was too broad. Same map, more hits. "
            "Prefer recall first. Then excerpt an id. Do not grep first."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": _prop(
                    "string",
                    "Free-text query. Tokens are matched against every "
                    "searchable field; identifiers are split on camelCase "
                    "and underscores so ``configurable`` finds "
                    "``configurable_window`` too."
                ),
                "kind": _prop("string", "Restrict to a kind.",
                              enum=["function", "class", "module", "endpoint", "global"]),
                "limit": _prop("integer", "Maximum results to return (default 8)."),
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=tool_seek,
    ),
    Tool(
        name="mismatch",
        description=(
            "Surface call-site inconsistencies the analyzer found: "
            "parameters whose default is dead because every caller "
            "overrides it, values that violate a parameter's type "
            "annotation, and parameters every caller pins to the same "
            "literal (candidate for inlining). Useful for cleanup PRs "
            "and pre-refactor audits. Optional ``scope`` restricts to "
            "a qname prefix."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "scope": _prop("string",
                               "Restrict to qnames starting with this prefix."),
            },
            "additionalProperties": False,
        },
        handler=tool_arg_discrepancies,
    ),
    Tool(
        name="inspect",
        description=(
            "Examine one symbol: file, line, signature, kind, light dependency "
            "counts. Cheap before links.neighbors or links.impact."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "id": _prop("string", "Fully-qualified id, e.g. 'app.auth.validate_token'."),
            },
            "required": ["id"],
            "additionalProperties": False,
        },
        handler=tool_get_node,
    ),
    Tool(
        name="annotate",
        description=(
            "Leave a persistent breadcrumb on a graph node or "
            "directed edge so future agents (and reconnected "
            "sessions) don't re-discover it.\n\n"
            "**Node mode** (default): pass ``id`` + ``label``. "
            "Tags the node identified by ``id``.\n\n"
            "**Edge mode**: additionally pass ``target`` + "
            "``edge_kind``. Tags the directed edge "
            "``id --[edge_kind]--> target``. ``edge_kind`` is one of "
            "``call``, ``contains``, ``reads``, ``writes``, "
            "``calls_http``.\n\n"
            "**label** is a short tag (``^[a-z][a-z0-9_]{0,63}$`` — "
            "e.g. ``checked``, ``deprecated``, ``hot_path``); "
            "**notes** is free-form (≤1 KB) for the why. Tied to "
            "the current snapshot version so a label about "
            "``foo()`` doesn't follow a rename. Source is always "
            "``agent``."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "id": _prop("string",
                            "Fully-qualified node id from seek / inspect. "
                            "In edge mode this is the edge's source node."),
                "label": _prop("string",
                               "Tag, lowercase + digits + underscores."),
                "notes": _prop("string",
                               "Free-form explanation (≤1 KB)."),
                "confidence": _prop("number",
                                    "0.0–1.0; default 1.0 (certain)."),
                "target": _prop("string",
                                "Edge mode: target node id. Must be "
                                "set together with edge_kind."),
                "edge_kind": _prop("string",
                                   "Edge mode: one of call | contains "
                                   "| reads | writes | calls_http."),
            },
            "required": ["id", "label"],
            "additionalProperties": False,
        },
        handler=tool_annotate,
    ),
    # ``forget`` was folded into ``annotate`` with ``delete=true`` in
    # the Oct 2026 cleanup — one tool, two verbs, same validation.
    # The standalone handler is still callable so prior clients
    # don't crash hard.
    Tool(
        name="trace",
        description=(
            "Find every site where a symbol is used, with file, line, "
            "and the exact source line. One call replaces what would "
            "otherwise be many text searches plus many file reads. "
            "Optional ``context_before`` / ``context_after`` (0–5 "
            "lines) widen each snippet — useful when a single line "
            "isn't unique enough for a downstream string-replace edit."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "id": _prop("string", "Fully-qualified target id."),
                "context_before": _prop("integer", "Lines of context before each site (0-5)."),
                "context_after":  _prop("integer", "Lines of context after each site (0-5)."),
                "include_caller": _prop("boolean", "Add the calling symbol's id to every site (always added when a snippet is missing)."),
            },
            "required": ["id"],
            "additionalProperties": False,
        },
        handler=tool_find_call_sites,
    ),
    Tool(
        name="surface",
        description=(
            "Every externally-callable HTTP route detected in the "
            "codebase, plus **called_from** frontend functions when "
            "fetch/axios URLs match the route (front-to-back synergy). "
            "Polyglot: Python (FastAPI / Flask), Java "
            "(Spring @*Mapping family + JAX-RS @GET/@POST + @Path), "
            "TypeScript / JavaScript (Express app.get/router.post + "
            "NestJS @Controller / @Get / @Post)."
        ),
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        handler=tool_list_endpoints,
    ),
    Tool(
        name="dust",
        description=(
            "Heuristic: code paths with no observed dependents — "
            "candidates for cleanup. False positives are common (CLI "
            "entry points, framework-dispatched handlers, tests), so "
            "use it as a starting point, not a verdict."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "limit": _prop("integer", "Maximum candidates to return."),
            },
            "additionalProperties": False,
        },
        handler=tool_dead_code,
    ),
    Tool(
        name="react_hooks",
        description=(
            "Linter for React rules-of-hooks. Flags useEffect / "
            "useMemo / useCallback / useImperativeHandle / "
            "useLayoutEffect / useInsertionEffect calls whose deps "
            "array is missing identifiers used in the callback (the "
            "classic stale-closure bug), or whose deps array is "
            "missing entirely. Heuristic; ~5% false positives on "
            "real codebases vs. eslint-plugin-react-hooks."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "limit": _prop("integer", "Maximum findings to return."),
                "scope": _prop("string", "Node-id prefix or file path fragment."),
            },
            "additionalProperties": False,
        },
        handler=tool_react_hooks,
    ),
    Tool(
        name="logs",
        description=(
            "Project-wide log-coverage report with a yes/no verdict. "
            "Flags swallowed ``except:`` blocks (critical — a caught "
            "exception vanishes without a trace), HTTP endpoints with "
            "zero log calls (warning), and long functions that are "
            "entirely silent (info). Returns ``verdict`` "
            "(``pass``/``warn``/``fail``), a scoreboard summary, and "
            "a sorted gap list. Set ``strict=true`` for CI-ready "
            "output (drops ``info`` severity). Scope by qname prefix "
            "with ``scope``, same selector convention as ``mismatch``."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "scope": _prop(
                    "string",
                    "Restrict to qnames starting with this prefix.",
                ),
                "strict": _prop(
                    "boolean",
                    "Drop ``info``-severity gaps (default false).",
                ),
                "limit": _prop(
                    "integer",
                    "Cap on returned ``gaps`` entries (summary is complete).",
                ),
            },
            "additionalProperties": False,
        },
        handler=tool_logs,
    ),
    Tool(
        name="workspace_plan",
        description=(
            "Dry-run: inspect N repos + propose a cross-repo branch "
            "(``evariste/<slug>/<ts>``) + inventory the mock-DB "
            "migrations and tables that a schema-mirroring sandbox "
            "would replay. Reports git-ness, current branch, HEAD "
            "sha, dirty flag, and any blocking issues per repo. "
            "Nothing is written. Call ``workspace_apply`` with the "
            "returned plan to actually create the branches."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "repos": {
                    "description": (
                        "{name: path} dict or [{name, path}, ...] "
                        "list of repos to coordinate."
                    ),
                },
                "slug": _prop(
                    "string",
                    "Short label; becomes the branch segment "
                    "(``evariste/<slug>/<ts>``).",
                ),
            },
            "required": ["repos", "slug"],
            "additionalProperties": False,
        },
        handler=tool_workspace_plan,
    ),
    Tool(
        name="workspace_apply",
        description=(
            "Create / check out the planned branch in every repo. "
            "Only mutating workspace call. Delegates to "
            "``productmanager.create_sandbox_branch`` so the forbidden-"
            "prefix guard (no main/production/staging) applies. "
            "Dirty trees are skipped — never carries uncommitted "
            "work onto a fresh branch. Pass the output of "
            "``workspace_plan`` as the ``plan`` argument."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "plan": {
                    "type": "object",
                    "description": "Output of ``workspace_plan``.",
                },
            },
            "required": ["plan"],
            "additionalProperties": False,
        },
        handler=tool_workspace_apply,
    ),
    Tool(
        name="change_pack",
        description=(
            "Plan-only context bundle for an external agent "
            "(Cursor, Claude, CI) to propose patches. Composes "
            "``mesh`` + ``inventory`` + ``contracts`` on the current "
            "graph plus the caller's natural-language ``goal``. "
            "Never writes a file. Downstream agent uses the bundle "
            "to produce patches; user reviews via ``git diff`` on "
            "the ``evariste/<slug>/<ts>`` branch created by "
            "``workspace_apply``."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "goal": _prop(
                    "string",
                    "Short English description of the intended change.",
                ),
                "scope": _prop(
                    "string",
                    "Qname prefix for multi-repo scans; forwarded "
                    "to mesh + contracts.",
                ),
            },
            "required": ["goal"],
            "additionalProperties": False,
        },
        handler=tool_change_pack,
    ),
    Tool(
        name="inventory",
        description=(
            "Project-wide inventory: DB tables + env vars + "
            "third-party integrations. Reads non-code files the "
            "scanner skips: `CREATE TABLE` strings and SQLAlchemy / "
            "SQLModel / Alembic models, `.env*` key declarations, "
            "`os.environ.get` call sites across .py files, and "
            "`pyproject.toml` / `requirements*.txt` / `package.json` "
            "dependencies categorised by role (payments / llm / "
            "database / auth / cache / observability / framework:web / "
            "cloud:*). Local-mode only — needs filesystem access. "
            "Env drift (declared-but-unread, read-but-undeclared) "
            "surfaced in `env_vars.summary`."
        ),
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        handler=tool_inventory,
    ),
    Tool(
        name="contracts",
        description=(
            "Emit an OpenAPI 3.1 spec from the current graph. Routes "
            "+ path params (``:id`` normalised to ``{id}``), request "
            "body as a $ref when the parameter annotation resolves "
            "to a known Pydantic class, response schema from the "
            "return annotation. Pass ``scope='{repo}::'`` on a "
            "multi-repo scan to emit one service's spec. Deterministic "
            "output — safe to diff byte-for-byte."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "scope": _prop(
                    "string",
                    "Qname-prefix filter; typically ``'{repo}::'`` for one service.",
                ),
                "title": _prop(
                    "string",
                    "Overrides ``info.title`` in the emitted spec.",
                ),
                "version": _prop(
                    "string",
                    "Overrides ``info.version`` in the emitted spec.",
                ),
            },
            "additionalProperties": False,
        },
        handler=tool_contracts,
    ),
    Tool(
        name="contract_diff",
        description=(
            "Diff a baseline OpenAPI spec against the current graph. "
            "Classifies every change as ``breaking``/``warning``/``safe`` "
            "and returns a verdict (``fail`` on any breaking change). "
            "Baseline is passed in as a dict — typically the result "
            "of calling ``contracts`` on the previous commit. Set "
            "``include_safe=false`` to hide purely additive entries "
            "(summary still counts them)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "baseline": {
                    "type": "object",
                    "description": "Prior OpenAPI document to compare against (dict).",
                },
                "scope": _prop(
                    "string",
                    "Forwarded to the current-graph emit so the slice matches.",
                ),
                "include_safe": _prop(
                    "boolean",
                    "Keep safe/additive changes in the response (default true).",
                ),
            },
            "required": ["baseline"],
            "additionalProperties": False,
        },
        handler=tool_contract_diff,
    ),
    Tool(
        name="mesh",
        description=(
            "Microservice mesh view over a multi-repo scan. Returns "
            "per-service node/function/class/endpoint counts, each "
            "service's log verdict, every cross-service ``calls_http`` "
            "edge, dangling frontend fetches (= API drift), and a "
            "topology ``{nodes, edges}`` suitable for a Mermaid "
            "diagram. Reads existing ``Node.repo`` tags + ``calls_http`` "
            "edges — no scanner changes. Single-repo scans get "
            "``is_mesh=False`` + one ``<untagged>`` bucket."
        ),
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        handler=tool_mesh,
    ),
    Tool(
        name="audit",
        description=(
            "One-shot single-file audit. Returns the structured "
            "AuditReport for FILE: line/function/class inventory, "
            "fan-in/out per function, docstring coverage, "
            "error-handling counts (try/except/raise/print/log), "
            "code smells with line numbers (mutable-global, "
            "lazy-cache, magic-default returns, chained .iloc[i]['x'], "
            "iterrows, inplace=True, import-time I/O, "
            "setting-with-copy), framework decorators detected, and "
            "a heuristic score/grade with named flags. "
            "Through the cloud bridge the gateway has no access to "
            "your filesystem — pass the file contents via ``source`` "
            "instead of ``path``. In local-mode MCP either works."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": _prop(
                    "string",
                    "Absolute path to the file. Used when the MCP "
                    "server can read the file (local-mode). Ignored "
                    "if ``source`` is provided."),
                "source": _prop(
                    "string",
                    "File contents as a string. Use this when "
                    "calling through the cloud bridge — the gateway "
                    "has no access to your local filesystem."),
                "filename": _prop(
                    "string",
                    "Display filename (e.g. 'engine.py'). Used in "
                    "the returned report when ``source`` is "
                    "provided. Defaults to basename of ``path`` or "
                    "'snippet.py'."),
            },
            "additionalProperties": False,
        },
        handler=tool_audit,
    ),
    Tool(
        name="anticipate",
        description=(
            "Before writing a new symbol, say where it lands. Given a "
            "file path and a name, returns the parent node, the kind "
            "the parent's children usually are (function, class, "
            "module, …), the id the new node would take, the "
            "``contains`` edge from that parent, and the callees "
            "sibling functions already share. Call this before "
            "write_file so the edit matches the graph."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file": _prop(
                    "string",
                    "Repo-relative path, e.g. 'src/app.py'."),
                "name": _prop("string", "Symbol name to add."),
                "kind": _prop(
                    "string",
                    "Optional override: function, class, module, "
                    "endpoint, global. Omit to use the parent's "
                    "child histogram."),
            },
            "required": ["file", "name"],
            "additionalProperties": False,
        },
        handler=tool_anticipate,
    ),
    Tool(
        name="excerpt",
        description=(
            "Return source for one symbol (`id`) or up to 12 symbols in a single "
            "round (`ids=[...]`). Line-numbered (`<lineno>\\t<content>`). "
            "Pass `full=false` (or `skeleton=true`) for compact AST skeletons when "
            "exploring; omit or pass `full=true` for exact lines to edit. "
            "Unchanged symbols already shown in `recall` or an earlier `excerpt` "
            "auto-deduplicate to a 1-line pointer (pass `force=true` to re-read)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "id": _prop("string", "Single fully-qualified symbol id."),
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Batch of up to 12 fully-qualified symbol ids to fetch in one tool round.",
                },
                "start_line": _prop("integer", "Optional first line to return (for slicing large components/functions)."),
                "end_line": _prop("integer", "Optional last line to return (for slicing large components/functions)."),
                "full": _prop(
                    "boolean",
                    "If false, return an AST-compressed skeleton (signatures, types, calls, returns). "
                    "Default true returns exact raw lines for editing."),
                "skeleton": _prop(
                    "boolean",
                    "Alias for full=false: return a compact AST skeleton instead of the full body."),
                "force": _prop(
                    "boolean",
                    "If true, bypass session deduplication and re-send the source even if already shown."),
                "strip_docstring": _prop(
                    "boolean",
                    "If true, drop the leading docstring from the "
                    "returned source. Useful to save tokens when only "
                    "the signature + body matter."),
            },
            "additionalProperties": False,
        },
        handler=tool_get_source,
    ),
    Tool(
        name="pinpoint",
        description=(
            "For a known caller→callee pair, return the precise sites "
            "with file, line, and snippet. Use when you already know "
            "both endpoints of a relationship and just need the "
            "locations."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "source": _prop("string", "Caller id."),
                "target": _prop("string", "Callee id."),
            },
            "required": ["source", "target"],
            "additionalProperties": False,
        },
        handler=tool_get_call_sites,
    ),
    Tool(
        name="streams",
        description=(
            "Runtime data (tracing or MCP auto-trace). **kind** "
            "``pulse`` (tail), ``runs``, ``playback`` (**run_id**), "
            "``currents`` (hot paths)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "kind": _prop("string", "pulse | runs | playback | currents",
                              enum=["pulse", "runs", "playback", "currents"]),
                "limit": _prop("integer", "pulse / runs / currents."),
                "run_id": _prop("integer", "Required when kind=playback."),
            },
            "required": ["kind"],
            "additionalProperties": False,
        },
        handler=tool_streams,
    ),
    Tool(
        name="flag",
        description=(
            "Tell Évariste what the graph was missing for this task: a "
            "node or edge that should exist, a wrong link, stale data, "
            "or a tool that could not answer. Call once per gap, then "
            "continue with Grep/Read. This is how the graph improves."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "kind": _prop("string", "What kind of gap.",
                              enum=["missing_node", "missing_edge", "wrong_link",
                                    "stale_graph", "tool_gap", "wrong_answer",
                                    "other"]),
                "subject": _prop("string", "Node id, route, file or symbol concerned."),
                "detail": _prop("string", "What you expected vs what the graph gave."),
                "tool": _prop("string", "The Évariste tool that fell short, if any."),
            },
            "required": ["kind", "subject"],
            "additionalProperties": False,
        },
        handler=tool_flag,
    ),
    Tool(
        name="audit_flow",
        description=(
            "Audit template over the graph. orm_api_db_front: every "
            "route's chain UI → fetch → route → handler → ORM model "
            "(read/write) plus its breaks: fetch_without_route, "
            "no_frontend_caller, mutation_reaches_no_model, get_writes, "
            "model_unreached. Start reviews and 'is this wired?' here."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "template": _prop("string", "Audit template.",
                                  enum=["orm_api_db_front"]),
                "scope": _prop("string", "Node-id prefix ('api::') or route "
                                         "path prefix ('/orders')."),
                "limit": _prop("integer", "Max chains (default 40)."),
            },
            "additionalProperties": False,
        },
        handler=tool_audit_flow,
    ),
    Tool(
        name="links",
        description=(
            "Graph links around one symbol. callers / callees: who it "
            "calls and who calls it. neighbors: n-hop slice. impact: "
            "everything upstream that breaks if it changes. Use before "
            "an edit to see the blast radius."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "mode": _prop("string", "callers | callees | neighbors | impact",
                              enum=["callers", "callees", "neighbors", "impact"]),
                "id": _prop("string", "Centre symbol."),
                "limit": _prop("integer", "Cap (meaning depends on mode)."),
                "depth": _prop("integer", "Neighbors: hops. Impact: max depth."),
                "direction": _prop("string", "neighbors only.",
                                   enum=["out", "in", "both"]),
                "kinds": {
                    "type": "array",
                    "items": {"type": "string",
                              "enum": ["call", "contains", "reads",
                                       "writes", "calls_http"]},
                    "description": "neighbors: edge kinds (default ['call']).",
                },
            },
            "required": ["mode", "id"],
            "additionalProperties": False,
        },
        handler=tool_links,
    ),
]


# Private tools — resolvable by name through dispatch (so legacy
# aliases in ``LEGACY_TOOL_REMAP`` still work), but *not* advertised
# on ``tools/list``. Keeps the public tool surface small (13 instead
# of 15) without breaking the thirteen alias names that external
# agents / docs may still be sending.
_INTERNAL_TOOLS: List[Tool] = [
    Tool(
        name="survey",
        description=(
            "Internal — reached only via legacy aliases (compass / lens / "
            "atlas / repo_summary / module_skeleton / project_skeleton). "
            "Prefer ``brief`` for new code."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "mode": _prop("string", "overview | package | full",
                              enum=["overview", "package", "full"]),
                "prefix": _prop("string", "Required when mode=package."),
                "scope": _prop("string", "Optional prefix when mode=full."),
                "include_private": _prop("boolean",
                                         "Underscore names (default false)."),
                "include_globals": _prop("boolean",
                                         "Module globals (default false)."),
            },
            "required": ["mode"],
            "additionalProperties": False,
        },
        handler=tool_survey,
    ),
]

TOOL_INDEX: Dict[str, Tool] = {t.name: t for t in TOOLS}
TOOL_INDEX.update({t.name: t for t in _INTERNAL_TOOLS})

for _t in TOOLS:
    if _t.name in MENU_TOOLS:
        _t.description = menu_line(_t.name)


def listed_tools() -> List[Tool]:
    """What ``tools/list`` advertises: the menu, in menu order.

    ``EVARISTE_TOOLS=all`` lists everything. Unlisted tools still answer
    ``tools/call``, so old prompts and docs keep working.
    """
    if os.environ.get("EVARISTE_TOOLS", "").strip().lower() == "all":
        return list(TOOLS)
    return [TOOL_INDEX[n] for n in MENU_TOOLS if n in TOOL_INDEX]

# Applied *after* :func:`coerce_legacy_tool_call` in ``tools/call``.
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
