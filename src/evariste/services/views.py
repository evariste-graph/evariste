"""Which branch the graph and Live read, per repo.

The chat works in the project checkout. By default the graph and Live
read that same checkout, so they follow the chat's branch. Either can be
pinned to another branch for one repo: it then reads a git worktree of
that branch (``.views/<view>/<repo>`` next to the checkouts), detached at
the branch's latest commit, so the chat's files never move.

Pins live in ``.views.json`` beside the checkouts. A pin to the branch the
chat is on is the same as following it, so it is dropped.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from evariste.services.repo_workspace import _current_branch, _git_check, _git_ok

log = logging.getLogger(__name__)

VIEWS = ("graph", "live")
PINS_FILE = ".views.json"
FETCH_DEPTH = 40


def pins(parent: Path) -> Dict[str, Dict[str, str]]:
    """``{view: {repo: branch}}``; a repo missing from a view follows the chat."""
    try:
        data = json.loads((parent / PINS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return {v: dict(data.get(v) or {}) for v in VIEWS}


def _save(parent: Path, data: Dict[str, Dict[str, str]]) -> None:
    (parent / PINS_FILE).write_text(json.dumps(data, indent=1), encoding="utf-8")


def _tree(parent: Path, view: str, repo_path: Path) -> Path:
    return parent / ".views" / view / repo_path.name


def resolve(repo_path: Path, branch: str) -> str:
    """The commit a view of ``branch`` shows: the newer of the local branch
    and the remote's, fetching the remote's when it is not known yet."""
    def sha(ref: str) -> str:
        return _git_ok(repo_path, ["rev-parse", "--verify", "-q", f"{ref}^{{commit}}"]).strip()

    remote = sha(f"refs/remotes/origin/{branch}")
    if not remote and not sha(f"refs/heads/{branch}"):
        _git_ok(repo_path, ["fetch", f"--depth={FETCH_DEPTH}", "origin",
                            f"+refs/heads/{branch}:refs/remotes/origin/{branch}"])
        remote = sha(f"refs/remotes/origin/{branch}")
    local = sha(f"refs/heads/{branch}")
    if local and remote and local != remote:
        # The remote's when the local branch is only behind it; local commits are never hidden.
        return remote if _is_ancestor(repo_path, local, remote) else local
    return local or remote


def _is_ancestor(repo_path: Path, old: str, new: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", old, new], cwd=str(repo_path),
                          capture_output=True, timeout=30).returncode == 0


def pin(parent: Path, view: str, name: str, repo_path: Path, branch: Optional[str]) -> Tuple[bool, str]:
    """Point ``view`` of one repo at ``branch``, or back at the chat with
    ``None`` (or the chat's own branch)."""
    if view not in VIEWS:
        return False, f"unknown view {view!r}"
    data = pins(parent)
    if not branch or branch == _current_branch(repo_path):
        data[view].pop(name, None)
        _save(parent, data)
        _drop_tree(repo_path, _tree(parent, view, repo_path))
        return True, f"{view} follows the chat"
    if branch.startswith("-") or ".." in branch or " " in branch:
        return False, f"invalid branch name {branch!r}"
    if not resolve(repo_path, branch):
        return False, f"no branch {branch} in this repo"
    data[view][name] = branch
    _save(parent, data)
    sync(parent, view, name, repo_path)
    return True, f"{view} shows {branch}"


def sync(parent: Path, view: str, name: str, repo_path: Path, *, update: bool = True) -> Optional[Path]:
    """Bring a pinned view's worktree to its branch's latest commit. Returns
    the worktree, or ``None`` when the view follows the chat. ``update=False``
    leaves an existing worktree where it is: its running app's watcher would
    rebuild on every file the checkout rewrites."""
    branch = pins(parent)[view].get(name)
    if not branch:
        return None
    if branch == _current_branch(repo_path):
        return None
    sha = resolve(repo_path, branch)
    if not sha:
        log.warning("%s pin %s of %s no longer resolves", view, branch, name)
        return None
    tree = _tree(parent, view, repo_path)
    try:
        if not (tree / ".git").exists():
            tree.parent.mkdir(parents=True, exist_ok=True)
            _git_ok(repo_path, ["worktree", "prune"])
            _git_check(repo_path, ["worktree", "add", "-f", "--detach", str(tree), sha])
        elif update and _git_ok(tree, ["rev-parse", "HEAD"]).strip() != sha:
            # Nobody edits a view's worktree; an install's lockfile is all it can hold.
            _git_check(tree, ["checkout", "-q", "-f", "--detach", sha])
    except RuntimeError as exc:
        log.warning("%s worktree for %s at %s failed: %s", view, name, branch, exc)
        return None
    return tree


def _drop_tree(repo_path: Path, tree: Path) -> None:
    if not tree.exists():
        return
    _git_ok(repo_path, ["worktree", "remove", "--force", str(tree)])
    if tree.exists():
        shutil.rmtree(tree, ignore_errors=True)
        _git_ok(repo_path, ["worktree", "prune"])


def paths(session, view: str, only: Optional[List[str]] = None) -> List[Tuple[str, Path]]:
    """``(repo, path)`` each repo's ``view`` reads: its worktree when pinned,
    the chat's checkout otherwise. With ``only``, just those repos move to
    their branch's latest commit."""
    out = []
    for repo in session.repos:
        update = only is None or repo.name in only
        tree = sync(session.parent, view, repo.name, repo.path, update=update) if session.persistent else None
        out.append((repo.name, tree or repo.path))
    return out


def labels(session, view: str) -> Dict[str, str]:
    """The branch each repo's ``view`` shows, by repo name."""
    pinned = pins(session.parent)[view] if session.persistent else {}
    return {r.name: pinned.get(r.name) or _current_branch(r.path) for r in session.repos}


def _live_public_base(store, tenant_id: str, project_id: str) -> str:
    """Permanent preview path ``/p/{hash}/`` (falls back to the old project live path)."""
    h = store.projects.ensure_preview_hash(tenant_id, project_id)
    if h:
        return f"/p/{h}/"
    return f"/user/projects/{project_id}/live/"


def _live_recipes(store, tenant_id: str, project_id: str, repos, public_base: str,
                  *, force: bool = False, only: Optional[List[str]] = None):
    """Infer+store launch recipes for repos that lack a verified one.

    A prior crash for a repo clears its verified flag so docs+LLM run again.
    """
    from evariste.services import preview_recipes as pr
    from evariste.services.preview import failures as preview_failures

    have = pr.load_all(store, tenant_id, project_id)
    for line in preview_failures(tenant_id, project_id):
        name = line.split(":", 1)[0].strip()
        recipe = have.get(name)
        if recipe is None:
            continue
        pr.mark_failed(recipe, line)
        pr.save_one(store, tenant_id, project_id, name, recipe)

    return pr.ensure_for_repos(
        store, tenant_id, project_id, repos, public_base,
        force=force, only=only,
    )


def _verify_live(
    store,
    tenant_id: str,
    project_id: str,
    recipes,
    preview_session,
    *,
    wait: bool = False,
) -> None:
    """URL-test each started app; hardcode cmd + the health path that answered.

    Frontends are verified first. By default (``wait=False``) this runs in a
    background thread so ``POST /preview/start`` returns immediately after
    spawning processes instead of blocking the "Launching…" button for minutes.
    """
    import threading
    from pathlib import Path

    from evariste.services import preview_recipes as pr
    from evariste.services.preview import last_log_line

    if preview_session is None:
        return
    # Frontends first, then backends.
    services = sorted(preview_session.services, key=lambda s: not s.frontend)

    def _worker() -> None:
        for svc in services:
            recipe = recipes.get(svc.repo)
            if recipe is None:
                continue
            if recipe.verified_at and not recipe.last_error:
                continue
            timeout = 120.0 if recipe.role == "backend" or recipe.kind == "dotnet" else 90.0
            try:
                pr.verify_and_persist(
                    store, tenant_id, project_id, svc.repo, recipe, svc.port,
                    timeout=timeout, log_line=last_log_line(svc),
                    checkout=Path(svc.cwd) if svc.cwd else None,
                )
            except Exception:
                log.warning("background preview verify failed for %s", svc.repo, exc_info=True)

    if wait:
        _worker()
    else:
        threading.Thread(
            target=_worker,
            name=f"preview-verify-{project_id}",
            daemon=True,
        ).start()


def run_live(session, store, tenant_id: str, project_id: str, graph, repos: List[str],
             *, reinfer: bool = False, wait: bool = False) -> List[str]:
    """Start or restart ``repos``' apps on what the Live view reads; why
    any could not run, one line each."""
    from evariste.services.preview import routes_by_repo, run
    from evariste.services.test_database import preview_env
    from evariste.services import runtimes as rt

    live_repos = paths(session, "live", only=repos)
    public_base = _live_public_base(store, tenant_id, project_id)
    recipes = _live_recipes(
        store, tenant_id, project_id, live_repos, public_base,
        force=reinfer, only=repos,
    )
    from evariste.services.databases import test_env_by_repo
    roots = [p for _, p in live_repos]
    runtime_versions = {
        lang: row["version"]
        for lang, row in rt.chosen_versions(store, tenant_id, project_id, roots).items()
    }
    problems = run(tenant_id=tenant_id, project_id=project_id,
                   repos=live_repos, only=repos,
                   public_base=public_base,
                   env=preview_env(store, tenant_id, project_id),
                   routes=routes_by_repo(graph),
                   branches=labels(session, "live"),
                   recipes=recipes,
                   repo_env=test_env_by_repo(store, tenant_id, project_id, [n for n, _ in live_repos]),
                   runtime_versions=runtime_versions)
    from evariste.services.preview import current as preview_current
    _verify_live(
        store, tenant_id, project_id, recipes,
        preview_current(tenant_id, project_id),
        wait=wait or reinfer,
    )
    return problems


def start_live(session, store, tenant_id: str, project_id: str, graph,
               *, reinfer: bool = False, wait: bool = False) -> None:
    """Start Live on what the Live view reads. A running one is kept.

    Each service gets its own launch recipe (seed/LLM → URL test in
    background → hardcode). ``reinfer`` forces a synchronous fresh pass
    (chat "fix preview").
    """
    from evariste.services.preview import current as preview_current, routes_by_repo, start
    from evariste.services.test_database import preview_env
    from evariste.services import runtimes as rt

    live_repos = paths(session, "live")
    public_base = _live_public_base(store, tenant_id, project_id)
    recipes = _live_recipes(
        store, tenant_id, project_id, live_repos, public_base, force=reinfer,
    )
    from evariste.services.databases import test_env_by_repo
    roots = [p for _, p in live_repos]
    runtime_versions = {
        lang: row["version"]
        for lang, row in rt.chosen_versions(store, tenant_id, project_id, roots).items()
    }
    preview = start(tenant_id=tenant_id, project_id=project_id,
                    repos=live_repos,
                    public_base=public_base,
                    env=preview_env(store, tenant_id, project_id),
                    routes=routes_by_repo(graph),
                    branches=labels(session, "live"),
                    recipes=recipes,
                    repo_env=test_env_by_repo(store, tenant_id, project_id, [n for n, _ in live_repos]),
                    runtime_versions=runtime_versions)
    _verify_live(
        store, tenant_id, project_id, recipes,
        preview or preview_current(tenant_id, project_id),
        wait=wait or reinfer,
    )


def fingerprint(session, view: str, only: Optional[List[str]] = None) -> Dict[str, str]:
    """``repo → path@sha`` of what ``view`` reads: a change means rebuild.
    ``only`` as in :func:`paths` (``[]`` moves no worktree)."""
    from evariste.services.repo_workspace import _read_head_sha
    return {name: f"{path}@{_read_head_sha(path)}"
            for name, path in paths(session, view, only=only)}
