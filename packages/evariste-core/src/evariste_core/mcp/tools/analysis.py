"""Checks over the graph: contracts, contract diff, mesh, react hooks, inventory, logs, audit, change pack."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from evariste_core.mcp.context import Context, clip
from evariste_core.graph.model import current_graph


def tool_arg_discrepancies(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Surface mismatches between a function's *declared* parameter contract and the *observed* literals passed at known."""
    scope = args.get("scope")
    findings: List[Dict[str, Any]] = []

    def _add(n: Node, pname: str, kind: str, annotation: Any, default: Any,
             observed: List[Any], detail: str, **extra: Any) -> None:
        findings.append({
            "kind": kind, "id": n.id, "file": n.file, "line": n.line,
            "param": pname, "annotation": annotation, "default": default,
            "observed": observed, "detail": detail, **extra,
        })

    for n in current_graph().nodes.values():
        if n.kind not in ("function", "endpoint") or not n.params:
            continue
        if scope and not (n.id == scope or n.id.startswith(scope + ".")):
            continue
        for pname, p in n.params.items():
            p = p or {}
            observed = p.get("observed") or []
            if not observed:
                continue
            default, annotation, calls = p.get("default"), p.get("annotation"), p.get("calls") or 0
            uniform = calls > 0 and not p.get("omitted") and not p.get("dynamic")

            if default is not None and uniform and calls > 1 and len(observed) == 1 and observed[0] != default:
                _add(n, pname, "unused_default", annotation, default, observed,
                     f"default {default} is never used; all {calls} known call site(s) pass {observed[0]}",
                     calls=calls)
                continue
            if annotation and "Literal[" in annotation:
                allowed = _extract_literal_set(annotation)
                extras = [v for v in observed if v not in allowed] if allowed is not None else []
                if extras:
                    _add(n, pname, "literal_mismatch", annotation, default, observed,
                         f"caller(s) pass {extras} but annotation only allows {sorted(allowed)}",
                         extras=extras)
                    continue
            if uniform and calls > 1 and len(observed) == 1:
                _add(n, pname, "single_value", annotation, default, observed,
                     f"all {calls} known call sites pass {observed[0]}; consider removing the parameter or inlining the value",
                     calls=calls)

    # Sort: literal_mismatch first (highest confidence), then unused_default, then single_value.
    severity = {"literal_mismatch": 0, "unused_default": 1, "single_value": 2}
    findings.sort(key=lambda f: (severity.get(f["kind"], 99),
                                  f["id"], f["param"]))
    return {
        "scope": scope or "(all)",
        "summary": {
            "total":              len(findings),
            "literal_mismatch":   sum(1 for f in findings
                                      if f["kind"] == "literal_mismatch"),
            "unused_default":     sum(1 for f in findings
                                      if f["kind"] == "unused_default"),
            "single_value":       sum(1 for f in findings
                                      if f["kind"] == "single_value"),
        },
        "findings": findings,
    }


def _extract_literal_set(annotation: str) -> Optional[set]:
    """Best-effort: pull the comma-separated values out of a ``Literal[...]`` annotation as a set of ``repr`` strings."""
    import re
    m = re.search(r"Literal\[(.*?)\]\s*$", annotation)
    if m is None:
        m = re.search(r"Literal\[(.*?)\]", annotation)
    if m is None:
        return None
    inside = m.group(1)
    if "[" in inside or "]" in inside:
        return None
    parts = [p.strip() for p in inside.split(",") if p.strip()]
    out = set()
    for p in parts:
        # Normalize quoting to match observed repr (single-quoted strings).
        if (p.startswith('"') and p.endswith('"')) \
                or (p.startswith("'") and p.endswith("'")):
            inner = p[1:-1]
            out.add(repr(inner))
        else:
            # Number / True / False / None — repr unchanged.
            out.add(p)
    return out or None


def tool_react_hooks(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Rules-of-hooks linter for React/Next.js codebases."""
    # Local import keeps the static_ts module load lazy — Python-only repos don't pay the tree-sitter cost just.
    from evariste_core.scanner.languages import typescript as static_ts
    findings = static_ts.find_hook_issues(current_graph())
    scope = str(args.get("scope") or "").strip()
    if scope:
        findings = [
            f for f in findings
            if any(str(f.get(k) or "").startswith(scope) or scope in str(f.get("file") or "")
                   for k in ("node_id", "id", "node"))
        ]
    limit = clip(args.get("limit"), default=200)
    return {
        "count": len(findings),
        "findings": findings[:limit],
        "note": (
            "Heuristic only — flags free identifiers in hook callbacks "
            "that aren't in the deps array. False positives are "
            "expected for stable refs / custom-hook return values; "
            "treat each finding as a hint, not a verdict."
        ),
    }


def tool_change_pack(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Plan-only change-proposal context bundle for an external agent."""
    from evariste_core.analysis import workspace
    goal = args.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        return {"error": "goal is required (short English description)"}
    scope = args.get("scope")
    source = ctx.source_path
    return workspace.plan_change(
        goal=goal,
        source_path=Path(source) if source else None,
        graph=current_graph(),
        scope=scope if isinstance(scope, str) else None,
    )


def tool_inventory(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Project-wide inventory: DB schemas + env vars + integrations."""
    from evariste_core.analysis import inventory
    source = ctx.source_path
    if not source:
        return {
            "error": (
                "inventory requires a local scanned path.  Run via "
                "``evariste mcp`` (local mode) — the hosted gateway "
                "has no filesystem to inspect."
            ),
        }
    return inventory.scan_inventory(source)


def tool_contracts(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Emit an OpenAPI 3.1 spec from the current graph."""
    from evariste_core.scanner import openapi as openapi_mod
    scope = args.get("scope")
    title = args.get("title") or "Évariste-emitted spec"
    version = args.get("version") or "0.0.0"
    return openapi_mod.emit_openapi(current_graph(), scope=scope, title=title, version=version)


def tool_contract_diff(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Diff a baseline OpenAPI spec against the current graph."""
    from evariste_core.analysis import contracts as cd_mod
    from evariste_core.scanner import openapi as openapi_mod
    baseline = args.get("baseline")
    if not isinstance(baseline, dict):
        return {
            "error": (
                "contract_diff requires ``baseline`` as a dict (the "
                "prior ``contracts`` output).  Call ``contracts`` on "
                "the baseline revision first, save the result, then "
                "pass it here."
            ),
        }
    scope = args.get("scope")
    include_safe = bool(args.get("include_safe", True))
    candidate = openapi_mod.emit_openapi(current_graph(), scope=scope)
    return cd_mod.diff_openapi(baseline, candidate, include_safe=include_safe)


def tool_mesh(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Multi-service / microservice mesh view."""
    from evariste_core.analysis import mesh
    return mesh.mesh_report(current_graph())


def tool_logs(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Project-wide log-coverage report."""
    from evariste_core.analysis import log_coverage
    scope = args.get("scope")
    strict = bool(args.get("strict", False))
    limit = clip(args.get("limit"), default=200)
    report = log_coverage.log_report(current_graph(), scope=scope, include_info=not strict)
    full = list(report.get("gaps") or [])
    report["gaps"] = full[:limit]
    report["gaps_total"] = len(full)
    return report


def tool_audit(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """One-shot single-file audit (graph metrics + code smells)."""
    # Lazy import — :mod:`evariste.analysis.audit` pulls in regex tables and (optionally) matplotlib at first use.
    import os as _os
    import tempfile as _tempfile

    from evariste_core.analysis import audit as _audit

    path = args.get("path")
    source = args.get("source")
    filename = (
        args.get("filename")
        or (path and _os.path.basename(path))
        or "snippet.py"
    )

    if not path and not source:
        raise ValueError(
            "audit requires either ``path`` (readable on the MCP "
            "server) or ``source`` (file contents as a string). "
            "Through the cloud bridge the gateway has no access "
            "to your filesystem — read the file locally and pass "
            "its contents via ``source``."
        )

    cleanup: Optional[Path] = None
    try:
        if source is not None:
            # Stage the bytes into a temp file so the existing ``static.scan(path, …)`` codepath works without a second.
            tmp = _tempfile.NamedTemporaryFile(
                mode="w", suffix=Path(filename).suffix or ".py",
                delete=False, encoding="utf-8",
            )
            tmp.write(source)
            tmp.close()
            target = Path(tmp.name)
            cleanup = target
        else:
            target = Path(str(path)).expanduser().resolve()
            if not target.exists():
                raise ValueError(
                    f"audit: path not found on the MCP server: {target}. "
                    "If you're talking to a remote gateway, the path "
                    "above does not exist on the gateway's filesystem; "
                    "pass the file contents via ``source`` instead."
                )
            if not target.is_file():
                raise ValueError(
                    f"audit: --path takes a single file; got a "
                    f"directory: {target}"
                )

        report = _audit.audit_file(target)
        # Substitute the temp path with the user-supplied display
        # name so the report doesn't expose the staging directory.
        if source is not None:
            report.path = filename
        return report.to_dict()
    finally:
        if cleanup is not None:
            try:
                cleanup.unlink()
            except OSError:
                # Best-effort cleanup; ``NamedTemporaryFile`` on macOS
                # occasionally races with the filesystem cache.
                pass


def tool_audit_flow(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Run an audit template over the active graph."""
    from evariste_core.analysis import stack_audit

    limit = max(1, min(int(args.get("limit") or 40), 120))
    return stack_audit.run(
        current_graph(), str(args.get("template") or "orm_api_db_front"),
        scope=(args.get("scope") or None), limit=limit,
    )
