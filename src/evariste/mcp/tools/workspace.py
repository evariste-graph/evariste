"""Multi-repo workspace plan / apply tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from evariste.mcp.context import Context


def _coerce_repos_arg(raw: Any) -> Dict[str, str]:
    """Normalise the ``repos`` argument of workspace tools.

    Accepts two shapes so a caller can pass whichever is less noisy
    in their MCP serialiser:

    * ``{"web": "/path/to/web", "api": "/path/to/api"}`` — a dict
      where keys are service names and values are paths.
    * ``[{"name": "web", "path": "/path/to/web"}, ...]`` — a list of
      objects, same semantics.

    Returns a plain ``{name: path_str}`` dict, raising ``ValueError``
    on anything else so the handler can convert to a structured
    error without logging stack traces.
    """
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items() if v}
    if isinstance(raw, list):
        out: Dict[str, str] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            path = item.get("path")
            if name and path:
                out[str(name)] = str(path)
        return out
    raise ValueError(
        "repos must be a dict {name: path} or a list of {name, path} objects"
    )


def tool_workspace_plan(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Plan (dry-run) a cross-repo workspace branch + mock-DB setup.

    Reads filesystem — local-mode only.  Combines three dry-runs:

    * :func:`workspace.plan_branches` — per-repo inspection
      (git-ness, current branch, HEAD, dirty flag, issues).
    * :func:`workspace.plan_mock_db`  — migrations + tables that
      a schema-mirroring sandbox DB would replay.
    * ``branch`` — the proposed ``evariste/<slug>/<ts>`` name.

    Nothing is written.  The caller inspects the plan, fixes any
    ``issues`` (dirty tree, missing path, forbidden branch), then
    calls ``workspace_apply`` with the ``branch`` + ``repos`` list.

    Args:

    * ``repos`` (required) — ``{name: path}`` or
      ``[{name, path}, ...]``.
    * ``slug`` (required) — human-readable change label; sanitised
      to a safe branch segment.
    """
    from evariste.analysis import workspace
    try:
        repos = _coerce_repos_arg(args.get("repos"))
    except ValueError as e:
        return {"error": str(e)}
    slug = args.get("slug")
    if not isinstance(slug, str) or not slug.strip():
        return {"error": "slug is required (short label for the change)"}
    plan = workspace.plan_branches(
        {name: Path(path) for name, path in repos.items()}, slug,
    )
    plan["mock_db"] = workspace.plan_mock_db(
        {name: Path(path) for name, path in repos.items()},
    )
    return plan


def tool_workspace_apply(args: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    """Create / check out the planned branch in every repo.

    This is the one mutating workspace call: it runs ``git``.
    Delegates to ``productmanager.create_sandbox_branch`` so the
    forbidden-prefix guard (no ``main``/``production``/…) applies
    uniformly.  Dirty trees are skipped (status ``'skipped'``) —
    we never carry uncommitted work onto a fresh branch.

    Args:

    * ``plan`` (required, object) — the output of
      ``workspace_plan``.  Must contain ``branch`` + ``repos``.
    """
    from evariste.analysis import workspace
    plan = args.get("plan")
    if not isinstance(plan, dict):
        return {"error": "plan is required (output of workspace_plan)"}
    return workspace.apply_branches(plan)
