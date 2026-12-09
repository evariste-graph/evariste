"""Multi-repo workspace plan / apply tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from evariste_core.mcp.context import Context


def _coerce_repos_arg(raw: Any) -> Dict[str, str]:
    """Normalise the ``repos`` argument of workspace tools."""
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
    """Plan (dry-run) a cross-repo workspace branch + mock-DB setup."""
    from evariste_core.analysis import workspace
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
    """Create / check out the planned branch in every repo."""
    from evariste_core.analysis import workspace
    plan = args.get("plan")
    if not isinstance(plan, dict):
        return {"error": "plan is required (output of workspace_plan)"}
    return workspace.apply_branches(plan)
