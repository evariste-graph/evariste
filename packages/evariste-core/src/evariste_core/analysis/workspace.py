"""Cross-repo workspace: one branch, N repos, structure-mirrored sandbox DB."""
from __future__ import annotations

import re
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from evariste_core.agent import product_manager as productmanager
from evariste_core.analysis.inventory import scan_inventory


# Branch naming

# Slugs are user-provided ("add-email-to-user") and need the same aggressive sanitisation as handles in.
_SLUG_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def slugify(raw: str) -> str:
    """Collapse arbitrary text to a branch-safe slug (<=48 chars)."""
    s = _SLUG_SAFE_RE.sub("-", (raw or "").strip()).strip("-._")
    return (s.lower() or "change")[:48]


def workspace_branch_name(slug: str, *, now: Optional[datetime] = None) -> str:
    """Return the canonical cross-repo branch name."""
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    return f"evariste/{slugify(slug)}/{ts}"


# Data classes

@dataclass(frozen=True)
class RepoStatus:
    """What :func:`plan_branches` reports per repo (dry run)."""
    name: str
    path: str
    is_git: bool
    current_branch: Optional[str]
    head: Optional[str]
    dirty: bool
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BranchAction:
    """What :func:`apply_branches` reports per repo (actual run)."""
    name: str
    path: str
    branch: str
    status: str   # "created" | "checked_out" | "unchanged" | "failed"
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Git helpers (read-only unless noted)

def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    """Run ``git -C <repo> <args>``, capturing stdout/stderr/text."""
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=False,
    )


def _current_branch(repo: Path) -> Optional[str]:
    r = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    return r.stdout.strip() if r.returncode == 0 else None


def _head_sha(repo: Path) -> Optional[str]:
    r = _git(repo, "rev-parse", "HEAD")
    return r.stdout.strip() if r.returncode == 0 else None


def _is_dirty(repo: Path) -> bool:
    """Working tree has user-visible uncommitted work (not Live noise)."""
    from evariste_core.ports import get_hooks
    try:
        return get_hooks().working_tree_dirty(repo)
    except Exception:
        return False


# Plan + apply

def _inspect_one(name: str, path: Path) -> RepoStatus:
    """Read-only inspection of one repo."""
    issues: List[str] = []
    if not path.exists():
        return RepoStatus(name=name, path=str(path), is_git=False,
                          current_branch=None, head=None, dirty=False,
                          issues=["path does not exist"])
    if not path.is_dir():
        return RepoStatus(name=name, path=str(path), is_git=False,
                          current_branch=None, head=None, dirty=False,
                          issues=["not a directory"])
    r = _git(path, "rev-parse", "--is-inside-work-tree")
    is_git = r.returncode == 0 and r.stdout.strip() == "true"
    if not is_git:
        return RepoStatus(name=name, path=str(path), is_git=False,
                          current_branch=None, head=None, dirty=False,
                          issues=["not a git repository"])
    current = _current_branch(path)
    head = _head_sha(path)
    dirty = _is_dirty(path)
    if dirty:
        issues.append(
            "working tree dirty — commit or stash before applying the plan"
        )
    return RepoStatus(name=name, path=str(path), is_git=True,
                      current_branch=current, head=head, dirty=dirty,
                      issues=issues)


def plan_branches(repos: Dict[str, Path], slug: str) -> Dict[str, Any]:
    """Dry-run inventory of what :func:`apply_branches` would do."""
    branch = workspace_branch_name(slug)
    statuses = [_inspect_one(name, Path(path)) for name, path in repos.items()]
    # Deterministic order so two plans over the same inputs compare clean.
    statuses.sort(key=lambda s: s.name)
    ready = all(s.is_git and not s.issues for s in statuses)
    return {
        "branch": branch,
        "slug": slug,
        "repos": [s.to_dict() for s in statuses],
        "ready": ready,
        "summary": {
            "total": len(statuses),
            "git_repos": sum(1 for s in statuses if s.is_git),
            "with_issues": sum(1 for s in statuses if s.issues),
        },
    }


def apply_branches(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Create / check out the planned branch in every repo."""
    branch = plan.get("branch")
    if not isinstance(branch, str):
        return {"error": "plan missing 'branch'; call plan_branches first"}

    results: List[BranchAction] = []
    for entry in plan.get("repos", []):
        name = entry.get("name", "?")
        path_str = entry.get("path", "")
        path = Path(path_str)
        if entry.get("issues"):
            results.append(BranchAction(
                name=name, path=path_str, branch=branch,
                status="skipped", message="; ".join(entry["issues"]),
            ))
            continue
        if not entry.get("is_git"):
            results.append(BranchAction(
                name=name, path=path_str, branch=branch,
                status="skipped", message="not a git repository",
            ))
            continue
        try:
            productmanager.create_sandbox_branch(path, branch)
        except productmanager.SandboxError as e:
            results.append(BranchAction(
                name=name, path=path_str, branch=branch,
                status="failed", message=str(e),
            ))
            continue
        # Did we create or just switch?  productmanager returns the branch name on success either way; look up.
        results.append(BranchAction(
            name=name, path=path_str, branch=branch,
            status="checked_out",
            message=f"on {branch}",
        ))

    results.sort(key=lambda a: a.name)
    return {
        "branch": branch,
        "actions": [a.to_dict() for a in results],
        "summary": {
            "total": len(results),
            "ok": sum(1 for a in results if a.status in ("checked_out", "created", "unchanged")),
            "skipped": sum(1 for a in results if a.status == "skipped"),
            "failed": sum(1 for a in results if a.status == "failed"),
        },
    }


# Mock DB plan (defers to productmanager for the actual compose + up)

def plan_mock_db(repos: Dict[str, Path]) -> Dict[str, Any]:
    """Inventory the migrations + schemas that a sandbox DB should mirror."""
    per_repo: List[Dict[str, Any]] = []
    for name, path in repos.items():
        p = Path(path)
        migrations: List[str] = []
        if p.is_dir():
            for mig in sorted(p.rglob("versions/*.py")):
                try:
                    migrations.append(str(mig.relative_to(p)))
                except ValueError:
                    migrations.append(str(mig))
        tables = []
        if p.is_dir():
            inv = scan_inventory(p)
            tables = sorted({t["name"] for t in inv["databases"]})
        per_repo.append({
            "name": name,
            "path": str(path),
            "migrations": migrations,
            "tables": tables,
        })

    per_repo.sort(key=lambda r: r["name"])
    return {
        "repos": per_repo,
        "summary": {
            "total_tables": sum(len(r["tables"]) for r in per_repo),
            "total_migrations": sum(len(r["migrations"]) for r in per_repo),
        },
        "next": [
            "evariste productmanager up --handle <handle>  "
            "# spin a local Postgres (never a prod URL — productmanager refuses)",
            "evariste productmanager run --repo <api_repo> -- alembic upgrade head  "
            "# replay migrations against the sandbox DB",
        ],
    }


# Change-pack: context bundle for an external agent

def plan_change(
    *,
    goal: str,
    source_path: Optional[Path] = None,
    graph: Any = None,
    scope: Optional[str] = None,
) -> Dict[str, Any]:
    """Emit a plan-only context bundle for a human / LLM to action."""
    from evariste_core.analysis import mesh
    from evariste_core.scanner import openapi as openapi_mod
    bundle: Dict[str, Any] = {
        "goal": goal,
        "mode": "plan_only",
        "scope": scope,
    }
    if graph is not None:
        bundle["mesh"] = mesh.mesh_report(graph)
        bundle["contracts"] = openapi_mod.emit_openapi(graph, scope=scope)
    else:
        bundle["mesh"] = None
        bundle["contracts"] = None
    if source_path is not None:
        try:
            bundle["inventory"] = scan_inventory(Path(source_path))
        except OSError as exc:
            bundle["inventory"] = {"error": f"inventory scan failed: {exc}"}
    else:
        bundle["inventory"] = None
    bundle["hint"] = (
        "This bundle is read-only context.  Pass it to an agent "
        "(Cursor, Claude, your CI) alongside the goal; the agent "
        "proposes patches, you review via git diff on the "
        "`evariste/<slug>/<ts>` branch created by workspace_apply."
    )
    return bundle


__all__ = [
    "slugify",
    "workspace_branch_name",
    "plan_branches",
    "apply_branches",
    "plan_mock_db",
    "plan_change",
]
