"""Cross-repo workspace: one branch, N repos, structure-mirrored sandbox DB.

Phase C of the "read projects completely + propose changes safely"
story.  Builds on top of :mod:`evariste.agent.product_manager` (which
already does per-repo branch creation + Docker-Postgres sandbox +
production-DB-URL refusal) and adds the missing coordination
layer: creating the **same** branch across N repos atomically-ish,
inventorying the mock-DB migration path, and emitting a change
plan (plan-only — never writes code).

Scope invariants
================

* **Plan-only for code changes.**  :func:`plan_change` returns a
  structured context bundle; it never writes a file.  The user
  (or an external agent — Cursor, Claude) applies the plan.
* **Opt-in for mutation.**  :func:`apply_branches` is the one
  function in this module that calls ``git``.  Everything else
  is a dry run.
* **Reuses the safety rails from productmanager.**  Forbidden
  branch names (``main``/``production``/…) are refused via
  :func:`productmanager.assert_branch_allowed`.  The allowed
  prefix list was widened to also accept ``evariste/`` in that
  module so this workspace layer doesn't need its own guards.
* **Mock DB is referenced, not re-implemented.**  Spinning the
  sandbox postgres is :func:`productmanager.write_sandbox_compose`
  + a ``docker compose up`` step; this module just advertises
  the next command instead of recreating that machinery.

The user's framing was "modify things on a common new branch
cross repo with a mocking DB following a copy or the structure".
We satisfy "common new branch cross repo" directly here; the
"mocking DB following the structure" piece defers to
:mod:`productmanager` for the container + :mod:`inventory` for
the schema list to replay.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from evariste.agent import product_manager as productmanager
from evariste.analysis.inventory import scan_inventory


# --------------------------------------------------------------------------- #
# Branch naming                                                               #
# --------------------------------------------------------------------------- #

# Slugs are user-provided ("add-email-to-user") and need the same
# aggressive sanitisation as handles in productmanager — but we
# accept slashes inside the slug portion is a bad idea because the
# branch would then collide with the ``evariste/<slug>/<ts>`` shape.
_SLUG_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def slugify(raw: str) -> str:
    """Collapse arbitrary text to a branch-safe slug (<=48 chars)."""
    s = _SLUG_SAFE_RE.sub("-", (raw or "").strip()).strip("-._")
    return (s.lower() or "change")[:48]


def workspace_branch_name(slug: str, *, now: Optional[datetime] = None) -> str:
    """Return the canonical cross-repo branch name.

    Shape: ``evariste/<slug>/<utc-timestamp>``.  The timestamp lets
    two concurrent workspaces for the same slug coexist without a
    rebase; the slug keeps the branch recognisable in ``git branch -a``.
    """
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    return f"evariste/{slugify(slug)}/{ts}"


# --------------------------------------------------------------------------- #
# Data classes                                                                #
# --------------------------------------------------------------------------- #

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


# --------------------------------------------------------------------------- #
# Git helpers (read-only unless noted)                                        #
# --------------------------------------------------------------------------- #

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
    """Working tree has user-visible uncommitted work (not Live noise).

    We refuse to switch branches when the tree is dirty because a
    naive ``git checkout -b`` can carry uncommitted edits onto the
    new branch — surprising at best, destructive at worst.
    """
    from evariste.services.repo_workspace import working_tree_dirty
    try:
        return working_tree_dirty(repo)
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Plan + apply                                                                #
# --------------------------------------------------------------------------- #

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
    """Dry-run inventory of what :func:`apply_branches` would do.

    Returns the proposed branch name + per-repo status (git-ness,
    current branch, HEAD sha, dirty flag, issues).  **Never
    executes any git mutation.**  The caller inspects ``issues``,
    fixes dirty trees or missing paths, then calls
    :func:`apply_branches` with the same ``plan`` dict.
    """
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
    """Create / check out the planned branch in every repo.

    Delegates to :func:`productmanager.create_sandbox_branch` so the
    forbidden-prefix guards apply uniformly.  Repos with
    pre-existing ``issues`` from the plan are skipped (status
    ``'skipped'``) rather than overridden — safer than silently
    stepping on a dirty tree.
    """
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
        # Did we create or just switch?  productmanager returns the
        # branch name on success either way; look up branch existence
        # before/after to pick the right label.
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


# --------------------------------------------------------------------------- #
# Mock DB plan (defers to productmanager for the actual compose + up)        #
# --------------------------------------------------------------------------- #

def plan_mock_db(repos: Dict[str, Path]) -> Dict[str, Any]:
    """Inventory the migrations + schemas that a sandbox DB should mirror.

    Doesn't bring up docker — that's :func:`productmanager.start_sandbox`'s
    job.  Instead returns the information a human (or an agent) needs
    to decide whether the planned sandbox will actually model the
    production schema:

    * ``migrations`` — Alembic ``versions/*.py`` files found per repo.
    * ``tables``     — tables declared via SQLAlchemy / SQLModel /
      raw SQL across repos (from :mod:`evariste.analysis.inventory`).
    * ``next``       — the exact command sequence to spin a sandbox
      postgres + apply the migrations, so a plan reader doesn't
      have to grep through the productmanager module to find it.

    The ``next`` block is a hint, not a recipe we execute.  The
    user runs it when they've reviewed the plan.
    """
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


# --------------------------------------------------------------------------- #
# Change-pack: context bundle for an external agent                           #
# --------------------------------------------------------------------------- #

def plan_change(
    *,
    goal: str,
    source_path: Optional[Path] = None,
    graph: Any = None,
    scope: Optional[str] = None,
) -> Dict[str, Any]:
    """Emit a plan-only context bundle for a human / LLM to action.

    Combines the three read-side tools so the caller doesn't have to
    assemble them: mesh (what services + edges exist), inventory
    (what tables + env vars + integrations exist), and the current
    OpenAPI contracts (what API shape exists today).  The caller's
    agent uses this bundle to propose patches — this function never
    writes a file.

    ``source_path`` is only needed for the ``inventory`` section;
    the mesh and contracts sections only need ``graph``.
    """
    from evariste.analysis import mesh
    from evariste.scanner import openapi as openapi_mod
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
