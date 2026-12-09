"""Runtime trace tools: runs, events, hot paths."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

from evariste_core.mcp.context import Context, clip
from evariste_core.runtime import tracer as runtime

# --- runtime tools (remote-only in attach mode) ---------------------------- #


def _runtime_events_source(ctx: Context) -> List[dict]:
    """Pick the right event source for runtime tools."""
    if ctx.events_store is not None:
        if ctx.tenant_id is not None:
            return ctx.events_store.events(ctx.tenant_id)
        return ctx.events_store.events()
    if ctx.server_url:
        return ctx.http_get("/api/runtime/history").get("events", [])
    return runtime.events()


def tool_list_runs(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    limit = clip(args.get("limit"), default=20)
    if ctx.events_store is not None:
        runs = ctx.events_store.runs(ctx.tenant_id) if ctx.tenant_id is not None else ctx.events_store.runs()
    elif ctx.server_url:
        data = ctx.http_get("/api/runs")
        runs = data.get("runs", [])
    else:
        runs = runtime.runs()
    return {"count": min(len(runs), limit), "runs": runs[:limit]}


def tool_get_run(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    run_id = int(args["run_id"])
    if ctx.events_store is not None:
        events = (
            ctx.events_store.run_events(ctx.tenant_id, run_id)
            if ctx.tenant_id is not None
            else ctx.events_store.run_events(run_id)
        )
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
    """Aggregate recent events into a per-qname summary, ranked by total time."""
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
