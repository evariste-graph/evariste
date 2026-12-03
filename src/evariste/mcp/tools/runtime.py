"""Runtime trace tools: runs, events, hot paths."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

from evariste.mcp.context import Context, clip
from evariste.runtime import tracer as runtime

# --- runtime tools (remote-only in attach mode) ---------------------------- #


def _runtime_events_source(ctx: Context) -> List[dict]:
    """Pick the right event source for runtime tools.

    Three modes, in priority order:

    1. ``ctx.events_store`` is set — we're the gateway, dispatching for
       a specific tenant whose events were pushed in via
       ``POST /v1/events``. Read from the per-tenant ring.
    2. ``ctx.server_url`` is set — we're an "attach mode" client (the
       legacy OSS path) and must HTTP-fetch from the user's local
       Évariste viz server.
    3. Otherwise — same process is being traced AND serving MCP, so
       read the local in-memory ring directly.

    Keeping this gating in one helper means the four runtime tool
    handlers stay short and identical-looking.
    """
    if ctx.events_store is not None and ctx.tenant_id:
        return ctx.events_store.events(ctx.tenant_id)
    if ctx.server_url:
        return ctx.http_get("/api/runtime/history").get("events", [])
    return runtime.events()


def tool_list_runs(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    limit = clip(args.get("limit"), default=20)
    if ctx.events_store is not None and ctx.tenant_id:
        runs = ctx.events_store.runs(ctx.tenant_id)
    elif ctx.server_url:
        data = ctx.http_get("/api/runs")
        runs = data.get("runs", [])
    else:
        runs = runtime.runs()
    return {"count": min(len(runs), limit), "runs": runs[:limit]}


def tool_get_run(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    run_id = int(args["run_id"])
    if ctx.events_store is not None and ctx.tenant_id:
        events = ctx.events_store.run_events(ctx.tenant_id, run_id)
    elif ctx.server_url:
        data = ctx.http_get(f"/api/runs/{run_id}/events")
        events = data.get("events", [])
    else:
        events = runtime.run_events(run_id)
    return {"run_id": run_id, "events": events, "count": len(events)}


def tool_recent_events(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    limit = clip(args.get("limit"), default=50)
    events = _runtime_events_source(ctx)
    # Tail — most recent events are the most interesting for "what just
    # happened?" debugging, and they're at the end of the ring.
    return {"count": min(len(events), limit), "events": events[-limit:]}


def tool_hot_paths(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Aggregate recent events into a per-qname summary, ranked by total time.

    Implementation note: we rank by ``count * mean_duration`` (= total
    time attributed to this qname across observed calls). That's a
    strictly better signal than either axis alone: a function called
    1000× for 1ms each is equally worth attention to one called once
    for 1s.
    """
    limit = clip(args.get("limit"), default=20)
    events = _runtime_events_source(ctx)

    by_qname: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"count": 0.0, "total_ms": 0.0, "errors": 0.0}
    )
    for ev in events:
        if ev.get("type") != "return":
            continue
        qn = ev.get("qname")
        if not qn:
            continue
        by_qname[qn]["count"] += 1
        by_qname[qn]["total_ms"] += float(ev.get("duration_ms") or 0.0)
        if ev.get("error"):
            by_qname[qn]["errors"] += 1

    rows = []
    for qn, agg in by_qname.items():
        n = int(agg["count"]) or 1
        rows.append({
            "qname": qn,
            "count": int(agg["count"]),
            "total_ms": round(agg["total_ms"], 3),
            "mean_ms": round(agg["total_ms"] / n, 3),
            "errors": int(agg["errors"]),
        })
    rows.sort(key=lambda r: r["total_ms"], reverse=True)
    return {"count": min(len(rows), limit), "hot_paths": rows[:limit]}
