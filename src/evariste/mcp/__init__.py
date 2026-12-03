"""Model Context Protocol (MCP) server for Évariste.

This turns the static call graph and the runtime trace into a tool surface
that AI coding agents (Cursor, Claude Desktop, custom ReAct loops, ...)
can query directly. Instead of grep-and-read, an agent can ask:

    callers("myapp.auth.validate_token")
    neighbors("myapp.api.create_order", depth=2)
    get_source("myapp.services.checkout.charge")
    hot_paths(limit=10)

…and get structured, line-accurate answers from the exact same graph the
UI renders. No LLM-side hallucination of call sites, no shotgun grep.

Protocol
========

We implement **MCP over stdio** (the transport used by Cursor and Claude
Desktop) directly, without pulling in the ``mcp`` SDK. The wire format
is JSON-RPC 2.0, one message per line::

    →  {"jsonrpc":"2.0","id":1,"method":"initialize","params":{...}}
    ←  {"jsonrpc":"2.0","id":1,"result":{...}}
    →  {"jsonrpc":"2.0","method":"notifications/initialized"}
    →  {"jsonrpc":"2.0","id":2,"method":"tools/list"}
    ←  {"jsonrpc":"2.0","id":2,"result":{"tools":[...]}}
    →  {"jsonrpc":"2.0","id":3,"method":"tools/call",
        "params":{"name":"inflow","arguments":{"id":"..."}}}
    ←  {"jsonrpc":"2.0","id":3,"result":{"content":[...]}}

Rolling our own keeps dependencies tight (core already depends on
fastapi/uvicorn/websockets/httpx — adding the ``mcp`` SDK would roughly
double the install footprint) and gives us direct control over tool
schemas, error shapes, and notification handling. If the SDK stabilises
and becomes a clear win later, swapping the 150-line dispatcher for it
is a contained change.

Two operating modes
===================

**Local.** ``evariste mcp --path PATH`` scans PATH and serves graph
queries from the in-process :data:`evariste.scanner.engine.GRAPH`. Runtime tools
degrade to "no data" because no user process is feeding events. This is
already useful: static impact analysis alone collapses "what breaks if I
change X?" from a grep spree into one call.

**Attach.** ``evariste mcp --server URL`` points at a running Évariste
(either a ``attach()``-ed FastAPI app at
``http://host:port/__evariste__`` or a standalone ``start()`` server at
``http://host:7878``). The MCP subprocess fetches the live graph over
HTTP and proxies runtime tools through the existing ``/api/*`` endpoints.
This is the differentiator: the agent sees *what actually ran*, with
captured args and timings — a view no static-only tool provides.

Stdio hygiene
=============

Stdout is sacred: everything going over it must be a valid MCP frame, or
the client drops the connection. All diagnostics therefore go to stderr
via :func:`_log`. No ``print`` anywhere in this module, and unexpected
exceptions from tool handlers become JSON-RPC errors, not tracebacks on
stdout.
"""
