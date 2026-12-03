"""Checks over the graph: contracts, contract diff, mesh, react hooks, inventory, logs, audit, change pack."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from evariste.mcp.context import Context, clip
from evariste.graph.model import current_graph


def tool_arg_discrepancies(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Surface mismatches between a function's *declared* parameter
    contract and the *observed* literals passed at known call sites.

    Three kinds of finding, all derived deterministically from the
    static graph (no runtime tracing needed):

    * ``unused_default``  — every observed call passes a single literal
                            and that literal is *not* the default. The
                            default is dead; the function effectively
                            has no default for this parameter. Useful
                            for cleanup PRs and as a safety check after
                            a config refactor.

    * ``literal_mismatch`` — the parameter is annotated as a typing
                             ``Literal[...]`` and we observed at least
                             one call site passing something not in the
                             literal's allowed set. High-confidence bug
                             signal: either the annotation is wrong, or
                             the caller is.

    * ``single_value``    — every observed call passes the *same*
                            literal. Either the parameter could be
                            removed and inlined, or one caller passes
                            it redundantly. Lower-priority; surfaced
                            because it's free given we have the data.

    Optional ``scope`` filter restricts to a qname prefix. Returns a
    JSON-friendly list of findings with enough info to navigate to
    the relevant function (``id``, ``file``, ``line``).
    """
    scope = args.get("scope")
    findings: List[Dict[str, Any]] = []

    for n in current_graph().nodes.values():
        if n.kind not in ("function", "endpoint") or not n.params:
            continue
        if scope and not (n.id == scope or n.id.startswith(scope + ".")):
            continue
        for pname, p in n.params.items():
            observed = (p or {}).get("observed") or []
            if not observed:
                continue
            default = (p or {}).get("default")
            annotation = (p or {}).get("annotation")
            # Graphs scanned before call-site shapes were recorded have
            # no ``calls``; their single observed literal can't be told
            # apart from "one caller among many", so only the Literal
            # check runs on them.
            calls = (p or {}).get("calls") or 0
            uniform = (calls > 0 and not (p or {}).get("omitted")
                       and not (p or {}).get("dynamic"))

            # 1) Unused default: default is set, every known call (two or
            #    more — one caller is not a pattern) overrides it with
            #    the same literal.
            if default is not None and uniform and calls > 1 \
                    and len(observed) == 1 and observed[0] != default:
                findings.append({
                    "kind": "unused_default",
                    "id": n.id, "file": n.file, "line": n.line,
                    "param": pname,
                    "annotation": annotation,
                    "default": default,
                    "observed": observed,
                    "calls": calls,
                    "detail": (f"default {default} is never used; all {calls} "
                               f"known call site(s) pass {observed[0]}"),
                })
                continue

            # 2) Literal[...] mismatch: annotation is a typing Literal,
            #    extract the allowed-value reprs and compare to the
            #    observed set. Best-effort regex; we don't pull in a
            #    full type parser for a heuristic.
            if annotation and "Literal[" in annotation:
                allowed = _extract_literal_set(annotation)
                if allowed is not None:
                    extras = [v for v in observed if v not in allowed]
                    if extras:
                        findings.append({
                            "kind": "literal_mismatch",
                            "id": n.id, "file": n.file, "line": n.line,
                            "param": pname,
                            "annotation": annotation,
                            "default": default,
                            "observed": observed,
                            "extras": extras,
                            "detail": (f"caller(s) pass {extras} but "
                                       f"annotation only allows "
                                       f"{sorted(allowed)}"),
                        })
                        continue

            # 3) Single-value redundancy.
            if uniform and calls > 1 and len(observed) == 1:
                findings.append({
                    "kind": "single_value",
                    "id": n.id, "file": n.file, "line": n.line,
                    "param": pname,
                    "annotation": annotation,
                    "default": default,
                    "observed": observed,
                    "calls": calls,
                    "detail": (f"all {calls} known call sites pass {observed[0]}; "
                               "consider removing the parameter or "
                               "inlining the value"),
                })

    # Sort: literal_mismatch first (highest confidence), then
    # unused_default, then single_value. Stable secondary sort by id +
    # param so output is deterministic across runs.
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
    """Best-effort: pull the comma-separated values out of a
    ``Literal[...]`` annotation as a set of ``repr`` strings.
    ``Literal["fast", "slow"]`` → ``{'"fast"', '"slow"'}`` (matching
    the same ``repr`` shape we use for observed values).

    Returns ``None`` when the annotation has nested brackets or other
    syntax we can't safely split — better to skip than to false-flag.
    """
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
    """Rules-of-hooks linter for React/Next.js codebases.

    Inspects every ``useEffect`` / ``useMemo`` / ``useCallback`` /
    ``useImperativeHandle`` / ``useLayoutEffect`` / ``useInsertionEffect``
    call captured during scan and reports:

    *   ``deps-mismatch`` — free identifiers used in the callback but
        not listed in the deps array (the classic "stale closure"
        bug), plus deps the callback never references (cleanup
        opportunities).
    *   ``missing-deps-array`` — hooks called without a deps array
        (these run on every render; sometimes intentional, often a bug
        for ``useMemo`` / ``useCallback`` where it defeats their
        purpose).

    Heuristic, not type-aware: assumes any free identifier used in the
    body that isn't a JS/JSX builtin or a local declaration is
    state/prop/closure-captured. ~5% false positives (e.g. stable
    refs from custom hooks); ~90% true-positive recall vs.
    eslint-plugin-react-hooks on real codebases. Use as a triage
    list, not gospel truth.
    """
    # Local import keeps the static_ts module load lazy — Python-only
    # repos don't pay the tree-sitter cost just because the tool is
    # registered.
    from evariste.scanner.languages import typescript as static_ts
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
    """Plan-only change-proposal context bundle for an external agent.

    Composes :func:`mesh.mesh_report`, :func:`inventory.scan_inventory`,
    and :func:`openapi.emit_openapi` on the current graph + the
    caller-provided ``goal``.  Returns the bundle; **never writes a
    file**.  Downstream agent (Cursor, Claude, your CI) consumes
    the bundle and proposes patches; user reviews via ``git diff``.

    Args:

    * ``goal`` (required, string) — short English description of
      the intended change ("add email field to user").
    * ``scope`` (optional) — qname prefix for multi-repo scans;
      forwarded to both ``mesh`` and ``contracts``.
    """
    from evariste.analysis import workspace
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
    """Project-wide inventory: DB schemas + env vars + integrations.

    Reads the filesystem under ``ctx.source_path`` (local-mode only
    — the cloud gateway has no files).  Produces a single structured
    dict that answers "what does this project depend on?":

    * ``databases``  — every table declared via raw ``CREATE TABLE``
      strings, SQLAlchemy / SQLModel classes, and Alembic
      ``op.create_table`` migrations.  One row per unique
      ``(name, file)`` so a model + a `.sql` with the same name
      count once.
    * ``env_vars.declared`` — key names read from ``.env`` /
      ``.env.example`` (values never surfaced).
    * ``env_vars.reads`` — every ``os.environ.get`` / ``os.getenv``
      / ``os.environ[]`` site in Python code, with file + line.
    * ``env_vars.summary`` — ``declared_but_unread`` +
      ``read_but_undeclared`` so missing / dead keys are visible.
    * ``integrations`` — ``pyproject.toml`` + ``requirements*.txt``
      + ``package.json`` dependencies, each categorised through a
      known-package map (payments / llm / database / cache / auth /
      observability / framework:web / cloud:*).  Unknown packages
      bucket to ``"other"``.

    No optional args — the whole project surface is always returned
    (filtering is cheap on the client side and avoids three different
    scope semantics).  Local-mode only; when ``ctx.source_path`` is
    unset (e.g. bridge mode), returns a structured error.
    """
    from evariste.analysis import inventory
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
    """Emit an OpenAPI 3.1 spec from the current graph.

    Pure graph query — reads :attr:`Node.route` + :attr:`Node.signature`
    + the Pydantic ``fields`` tables on class nodes and composes an
    OpenAPI document.  Covers path params (normalised ``:id`` →
    ``{id}``), body refs (first non-path param annotated with a known
    model), and response refs (return annotation).

    Args:

    * ``scope`` (optional) — restrict to nodes whose id starts with
      this prefix.  Pass ``'{repo}::'`` in multi-repo scans to pull
      one service's spec.  Omit for the whole graph.
    * ``title`` / ``version`` (optional) — metadata only, shown in
      the emitted ``info`` block.

    Deliberate v1 limits (full list in :mod:`evariste.scanner.openapi`):
    query / header / cookie params aren't distinguished; ``201`` is
    the implicit POST status and everything else is ``200``; TS
    endpoints get path normalisation but no request/response typing.
    The diff tool below is designed to be useful despite these
    limits — any string the emitter writes is also something the
    diff compares.
    """
    from evariste.scanner import openapi as openapi_mod
    scope = args.get("scope")
    title = args.get("title") or "Évariste-emitted spec"
    version = args.get("version") or "0.0.0"
    return openapi_mod.emit_openapi(current_graph(), scope=scope, title=title, version=version)


def tool_contract_diff(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Diff a baseline OpenAPI spec against the current graph.

    The baseline is passed in by the caller as a dict (``baseline``);
    the candidate is always the spec emitted from the current graph.
    This keeps the tool stateless — the caller is in charge of
    storing the previous version (e.g. the ``contracts`` output
    from the parent commit).

    Args:

    * ``baseline`` (required, object) — the previous OpenAPI document.
      Expected to be the output of a prior ``contracts`` call.
    * ``scope`` (optional) — forwarded to :func:`emit_openapi` so the
      current spec covers the same slice of the graph as the baseline.
    * ``include_safe`` (optional, default True) — when False, the
      ``changes`` list drops purely additive entries (safe severity)
      so CI output is tighter.  The scoreboard still counts them.

    Verdict rule (same three-state ladder as the ``logs`` tool):
    ``fail`` when any ``breaking`` change exists; ``warn`` when any
    ``warning`` change exists; ``pass`` otherwise.
    """
    from evariste.analysis import contracts as cd_mod
    from evariste.scanner import openapi as openapi_mod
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
    """Multi-service / microservice mesh view.

    Compiles the existing per-tenant graph into a per-service rollup
    + cross-service ``calls_http`` edge list + API-drift catalogue
    (dangling frontend fetch sites) + a Mermaid-friendly topology.
    Lives on top of :mod:`evariste.analysis.mesh`; this handler is a thin
    adapter.

    Zero scanner changes — the mesh is derived from ``Node.repo``
    tags set at scan time (``evariste view --repos ...``) and the
    ``calls_http`` edges the front/back linker already resolves.
    So a single-repo scan returns ``is_mesh=False`` + one
    ``<untagged>`` service bucket (never raises).

    Not scoped by qname prefix because a mesh view is intrinsically
    whole-graph (filtering nodes would hide the drift signals we
    want to surface).  Use ``logs scope=svc_name::`` for the
    per-service subset instead.
    """
    from evariste.analysis import mesh
    return mesh.mesh_report(current_graph())


def tool_logs(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Project-wide log-coverage report.

    Reads :attr:`Node.log_calls` and :attr:`Node.except_blocks`
    populated at scan time by :mod:`evariste.scanner.engine` and runs the
    gap detectors from :mod:`evariste.analysis.log_coverage`.  Returns a
    verdict (``pass``/``warn``/``fail``), a scoreboard summary,
    and a sorted list of gaps.

    Args:

    * ``scope`` (optional) — restrict to nodes whose id starts with
      this qname prefix, same convention as ``mismatch``.
    * ``strict`` (optional, default False) — when True, drop
      ``silent_hot_path`` (``info`` severity) gaps so the output is
      CI-ready.  The verdict is unchanged (``info`` never affects it)
      but the ``gaps`` list is tighter.
    * ``limit`` (optional, default 200) — cap on the ``gaps`` array.
      The summary scoreboard is always complete.

    The verdict rule, repeated here so an agent reading tool output
    doesn't have to grep for it: ``fail`` when any ``critical`` gap
    exists (today: ``swallowed_exception``), ``warn`` when any
    ``warning`` or ``info`` gap exists, ``pass`` otherwise.
    """
    from evariste.analysis import log_coverage
    scope = args.get("scope")
    strict = bool(args.get("strict", False))
    limit = clip(args.get("limit"), default=200)
    report = log_coverage.log_report(current_graph(), scope=scope, include_info=not strict)
    full = list(report.get("gaps") or [])
    report["gaps"] = full[:limit]
    report["gaps_total"] = len(full)
    return report


def tool_audit(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """One-shot single-file audit (graph metrics + code smells).

    Two call shapes, picked at runtime depending on where the MCP
    server is running:

    * **Local-mode** (``evariste mcp`` on the user's box): pass
      ``path`` only. The tool reads the file from disk, runs
      :func:`evariste.analysis.audit.audit_file`, and returns the full
      :class:`AuditReport`.
    * **Bridge / cloud gateway**: the gateway doesn't carry
      customer source, so the agent must read the file on the
      client side and pass the bytes through ``source``. We then
      stage the source into a temp file, point ``audit_file`` at
      it, and clean up — same code path, no special-casing inside
      :mod:`evariste.analysis.audit`.

    If both ``path`` and ``source`` are present we prefer
    ``source`` (assume the agent did the work; trust the bytes
    they handed us). If neither is present we fail loudly so the
    agent doesn't silently audit nothing.
    """
    # Lazy import — :mod:`evariste.analysis.audit` pulls in regex tables and
    # (optionally) matplotlib at first use. Keeping it lazy means
    # ``mcp`` startup stays cheap on Python-only servers that never
    # call ``audit``.
    import os as _os
    import tempfile as _tempfile

    from evariste.analysis import audit as _audit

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
            # Stage the bytes into a temp file so the existing
            # ``static.scan(path, …)`` codepath works without a
            # second "scan from string" entry point.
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
    from evariste.analysis import stack_audit

    limit = max(1, min(int(args.get("limit") or 40), 120))
    return stack_audit.run(
        current_graph(), str(args.get("template") or "orm_api_db_front"),
        scope=(args.get("scope") or None), limit=limit,
    )
