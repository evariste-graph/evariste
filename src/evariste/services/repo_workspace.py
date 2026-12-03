"""Persistent multi-repo checkout the dashboard chat edits.

Each project gets a directory on the Fly volume (or
``~/.evariste/workspaces`` on a laptop). Every attached GitHub /
Git repo is a real git clone inside it. A chat turn writes
files, then we commit **per repo** so revert and push are ordinary
git. The clone is kept; the next turn continues on the same branch.

The temp-dir apply session still exists for tests. Production ask
uses this module.
"""
from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from evariste.repositories import Store
from evariste.services.apply_session import ApplyRepo, ApplySession

log = logging.getLogger(__name__)


def workspace_root() -> Path:
    """Fly mounts the volume at ``/data``. Elsewhere, home."""
    override = os.environ.get("EVARISTE_WORKSPACE_ROOT")
    if override:
        return Path(override)
    if Path("/data").is_dir():
        return Path("/data/workspaces")
    return Path.home() / ".evariste" / "workspaces"


def project_dir(tenant_id: str, project_id: str) -> Path:
    return workspace_root() / tenant_id / project_id


BRANCH_PREFIX = "evariste/"
_STOP_WORDS = frozenset(
    "a an the on in of for to and with my me our new branch please can you "
    "create add make build this that it".split()
)


def new_branch_name(request: str) -> str:
    """``evariste/<first words of the request>-<4 hex>``, one per change."""
    import re
    import secrets

    words = [w for w in re.findall(r"[a-z0-9]+", (request or "").lower())
             if w not in _STOP_WORDS]
    slug = "-".join(words[:5])[:40].strip("-") or "change"
    return f"{BRANCH_PREFIX}{slug}-{secrets.token_hex(2)}"


@dataclass
class RepoHead:
    name: str
    path: Path
    sha: str
    branch: str
    dirty: bool


@dataclass
class RepoBranches:
    """A repo's branches: local ones and the remote's heads, by name."""

    name: str
    current: str
    default: str
    local: List[str] = field(default_factory=list)
    remote: List[str] = field(default_factory=list)


_WORKSPACE_LOCKS: Dict[Tuple[str, str], threading.Lock] = {}
_WORKSPACE_LOCKS_GUARD = threading.Lock()
_CLONE_FAIL_UNTIL: Dict[Tuple[str, str, str], float] = {}
_CLONE_FAIL_TTL_S = 30.0


def clear_clone_failures(tenant_id: str, project_id: str) -> None:
    prefix = (tenant_id, project_id)
    for k in [k for k in list(_CLONE_FAIL_UNTIL) if k[:2] == prefix]:
        _CLONE_FAIL_UNTIL.pop(k, None)


def _project_lock(tenant_id: str, project_id: str) -> threading.Lock:
    key = (tenant_id, project_id)
    with _WORKSPACE_LOCKS_GUARD:
        lock = _WORKSPACE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _WORKSPACE_LOCKS[key] = lock
        return lock


def ensure_workspace(
    *,
    tenant_id: str,
    project_id: str,
    store: Store,
    branch: Optional[str] = None,
    repo_branches: Optional[Dict[str, str]] = None,
) -> Optional[ApplySession]:
    """Clone missing repos and reuse existing ones.

    With ``branch``, every repo is switched to it, creating it from the
    repo's default branch when it does not exist yet. ``repo_branches``
    names a branch per repo (by repo name) and wins over ``branch``.
    Without either, each repo stays on whatever it has checked out.
    """
    with _project_lock(tenant_id, project_id):
        return _ensure_workspace_locked(
            tenant_id=tenant_id,
            project_id=project_id,
            store=store,
            branch=branch,
            repo_branches=repo_branches,
        )


def _ensure_workspace_locked(
    *,
    tenant_id: str,
    project_id: str,
    store: Store,
    branch: Optional[str] = None,
    repo_branches: Optional[Dict[str, str]] = None,
) -> Optional[ApplySession]:
    chosen = {k.lower(): v for k, v in (repo_branches or {}).items()}
    from evariste.services.scanning import _CLONE_URL_BUILDERS, _git_shallow_clone, _redact

    repos = store.repos.list_for_project(tenant_id, project_id)
    if not repos:
        return None
    parent = project_dir(tenant_id, project_id)

    # Local-disk repositories (`provider == "local"`): point directly at the
    # on-disk directory without any remote OAuth or shallow clone.
    local_only = [r for r in repos if r.provider == "local"]
    if local_only and len(local_only) == len(repos):
        parent.mkdir(parents=True, exist_ok=True)
        local_apply: List[ApplyRepo] = []
        for repo in local_only:
            lpath = Path(repo.provider_repo_id or "").expanduser()
            if not lpath.is_dir():
                continue
            target = chosen.get(repo.name.lower()) or branch
            if target and (lpath / ".git").exists():
                try:
                    _ensure_branch(lpath, target)
                except Exception:
                    pass
            cur_branch = _current_branch(lpath) if (lpath / ".git").exists() else (repo.default_branch or "main")
            local_apply.append(ApplyRepo(name=repo.name, path=lpath, branch=cur_branch))
        if local_apply:
            root = local_apply[0].path if len(local_apply) == 1 else local_apply[0].path.parent
            return ApplySession(
                root=root,
                branch=(branch if not chosen else None) or local_apply[0].branch,
                repos=local_apply,
                parent=parent,
                persistent=True,
                tenant_id=tenant_id,
                project_id=project_id,
            )
    # Fast path: when every repo is already cloned on disk and no branch
    # switch was requested, skip OAuth token refreshes and git set-url spawns.
    if not branch and not repo_branches and parent.is_dir():
        fast: List[ApplyRepo] = []
        for repo in repos:
            if not repo.provider:
                continue
            dest = parent / repo.name.replace("/", "__")
            if (dest / ".git").is_dir():
                cached_head = _HEADS_CACHE.get(str(dest))
                cur_branch = (
                    cached_head[1].branch
                    if cached_head is not None
                    else _current_branch(dest)
                )
                fast.append(ApplyRepo(name=repo.name, path=dest, branch=cur_branch))
            else:
                fast = []
                break
        if fast and len(fast) == sum(1 for r in repos if r.provider):
            root = fast[0].path if len(fast) == 1 else parent
            return ApplySession(
                root=root,
                branch=fast[0].branch,
                repos=fast,
                parent=parent,
                persistent=True,
                tenant_id=tenant_id,
                project_id=project_id,
            )
    integrations = {row.provider: row for row in store.integrations.list(tenant_id)}
    parent.mkdir(parents=True, exist_ok=True)
    cloned: List[ApplyRepo] = []
    now = time.monotonic()
    for repo in repos:
        if not repo.provider:
            continue
        builder = _CLONE_URL_BUILDERS.get(repo.provider)
        integration = integrations.get(repo.provider)
        if builder is None or integration is None or not integration.access_token:
            continue
        dest_name = repo.name.replace("/", "__")
        dest = parent / dest_name
        url = builder(repo.name, integration.access_token)
        fail_key = (tenant_id, project_id, repo.name)
        try:
            if (dest / ".git").is_dir():
                _set_origin(dest, url)
                if not (dest / ".git" / "info" / ".evariste-identity").exists():
                    _ensure_identity(dest)
            else:
                if _CLONE_FAIL_UNTIL.get(fail_key, 0.0) > now and not branch and not repo_branches:
                    continue
                if dest.exists():
                    # Incomplete previous clone.
                    import shutil
                    shutil.rmtree(dest, ignore_errors=True)
                _git_shallow_clone(url, dest, timeout_s=90)
                _ensure_identity(dest)
                _CLONE_FAIL_UNTIL.pop(fail_key, None)
            target = chosen.get(repo.name.lower()) or branch
            if target:
                _ensure_branch(dest, target)
            cloned.append(ApplyRepo(name=repo.name, path=dest, branch=_current_branch(dest)))
        except subprocess.CalledProcessError as exc:
            _CLONE_FAIL_UNTIL[fail_key] = time.monotonic() + _CLONE_FAIL_TTL_S
            raw_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else str(exc.stderr or "")
            clean_err = _redact(raw_err, integration.access_token).strip()[:240]
            log.warning("workspace clone failed for %s: %s", repo.name, clean_err or exc.returncode)
            continue
        except Exception:
            _CLONE_FAIL_UNTIL[fail_key] = time.monotonic() + _CLONE_FAIL_TTL_S
            log.warning("workspace clone failed for %s", repo.name, exc_info=True)
            continue
    if not cloned:
        return None
    root = cloned[0].path if len(cloned) == 1 else parent
    return ApplySession(
        root=root,
        branch=(branch if not chosen else None) or cloned[0].branch,
        repos=cloned,
        parent=parent,
        persistent=True,
        tenant_id=tenant_id,
        project_id=project_id,
    )


_HEADS_CACHE: Dict[str, Tuple[float, RepoHead]] = {}
_HEADS_TTL_S = 1.5


def heads(session: ApplySession) -> List[RepoHead]:
    now = time.monotonic()
    out: List[RepoHead] = []
    for repo in session.repos:
        key = str(repo.path)
        cached = _HEADS_CACHE.get(key)
        if cached is not None and now - cached[0] < _HEADS_TTL_S and cached[1].name == repo.name:
            out.append(cached[1])
            continue
        lines = _git_ok(repo.path, ["status", "--porcelain=v2", "--branch"]).splitlines()
        sha = ""
        branch = repo.branch or ""
        for ln in lines:
            if ln.startswith("# branch.oid "):
                oid = ln[len("# branch.oid "):].strip()
                if oid != "(initial)":
                    sha = oid
            elif ln.startswith("# branch.head "):
                head_name = ln[len("# branch.head "):].strip()
                branch = "" if head_name == "(detached)" else head_name
        if not sha:
            sha = _git_ok(repo.path, ["rev-parse", "HEAD"]).strip()
        head = RepoHead(
            name=repo.name,
            path=repo.path,
            sha=sha,
            branch=branch,
            dirty=working_tree_dirty(repo.path),
        )
        _HEADS_CACHE[key] = (now, head)
        out.append(head)
    return out


def list_branches(session: ApplySession, *, refresh: bool = False) -> List[RepoBranches]:
    """Each repo's local branches and the remote's as last fetched; the
    remote is asked again only with ``refresh``."""
    from evariste.services.git_versions import versions

    out: List[RepoBranches] = []
    for repo in session.repos:
        rv = versions(repo.path, repo.name, refresh=refresh)
        out.append(RepoBranches(
            name=repo.name, current=rv.current, default=rv.default,
            local=sorted(b.name for b in rv.branches if b.local),
            remote=sorted(b.name for b in rv.branches if b.remote)))
    return out


def list_files(session: ApplySession, query: str = "", limit: int = 50) -> List[str]:
    """Tracked files, as paths from the checkout root, matching ``query``."""
    needle = query.strip().lower()
    root = session.root.resolve()
    out: List[str] = []
    for repo in session.repos:
        path = repo.path.resolve()
        prefix = "" if path == root else f"{path.relative_to(root)}/"
        for rel in _git_ok(repo.path, ["ls-files"]).splitlines():
            full = prefix + rel
            if needle in full.lower():
                out.append(full)
                if len(out) >= limit:
                    return out
    return out


def _clear_stale_git_locks(repo: Path, *, max_age_s: float = 15.0) -> None:
    """Remove orphaned ``.git/*.lock`` files left behind by a crashed git process
    (e.g. when the disk filled up mid-add) so subsequent commits and pushes succeed."""
    git_dir = repo / ".git"
    if not git_dir.is_dir():
        return
    cutoff = time.time() - max_age_s
    for lock in (git_dir / "index.lock", git_dir / "HEAD.lock", git_dir / "packed-refs.lock"):
        try:
            if lock.is_file() and lock.stat().st_mtime < cutoff:
                lock.unlink()
                log.info("removed stale git lock %s", lock)
        except OSError:
            pass


def stash_changes(session: ApplySession, note: str) -> List[str]:
    """Set aside a read-only turn's edits (``git stash``), never delete them."""
    stashed = []
    for repo in session.repos:
        _clear_stale_git_locks(repo.path)
        if _git_ok(repo.path, ["status", "--porcelain"]).strip():
            _git_ok(repo.path, ["stash", "push", "--include-untracked", "-m", note])
            _HEADS_CACHE.pop(str(repo.path), None)
            stashed.append(repo.name)
    return stashed


def commit_session(
    session: ApplySession,
    message: str,
    *,
    store: Optional[Store] = None,
    snapshot_version: Optional[str] = None,
    only: Optional[List[str]] = None,
    limit: int = 72,
) -> List[dict]:
    """Commit dirty files in each repo (or the repos named in ``only``).
    One commit per repo that changed; ignored files stay out.

    Returns rows ``{repo, sha, message}`` for the dashboard timeline.
    ``limit`` is how much of the first line is kept: chat turns stay
    short, a commit typed in Git may use the whole message.
    """
    text = (message or "edit").strip().splitlines()[0][:limit] or "edit"
    rows: List[dict] = []
    for repo in session.repos:
        if only is not None and repo.name not in only:
            continue
        _clear_stale_git_locks(repo.path)
        _ensure_identity(repo.path)
        _git_ok(repo.path, ["add", "-A"])
        porcelain = _git_ok(repo.path, ["status", "--porcelain"]).strip()
        if not porcelain:
            _HEADS_CACHE.pop(str(repo.path), None)
            continue
        proc = subprocess.run(
            ["git", "commit", "-m", text],
            cwd=str(repo.path),
            capture_output=True,
            text=True,
            timeout=30,
        )
        _HEADS_CACHE.pop(str(repo.path), None)
        if proc.returncode != 0:
            log.warning("commit failed in %s: %s", repo.name, proc.stderr[:300])
            continue
        sha = _git_ok(repo.path, ["rev-parse", "HEAD"]).strip()
        rows.append({"repo": repo.name, "sha": sha, "message": text})
        if store is not None and session.tenant_id and session.project_id:
            store.revisions.put(
                session.tenant_id,
                session.project_id,
                repo.name,
                sha,
                text,
                snapshot_version,
            )
    return rows


def revert_repo(session: ApplySession, repo_name: str, sha: str) -> str:
    """Hard-reset one repo to ``sha``. Other repos stay put."""
    repo = _find(session, repo_name)
    _clear_stale_git_locks(repo.path)
    _git_check(repo.path, ["reset", "--hard", sha])
    _HEADS_CACHE.pop(str(repo.path), None)
    return _git_ok(repo.path, ["rev-parse", "HEAD"]).strip()


def current_branches(session: ApplySession,
                     repo_name: Optional[str] = None) -> List[tuple]:
    """``(repo, current branch, default branch)`` for each targeted repo."""
    targets = [_find(session, repo_name)] if repo_name else list(session.repos)
    return [(r.name, _current_branch(r.path), _default_branch(r.path)) for r in targets]


def push_head(session: ApplySession, repo_name: Optional[str] = None) -> List[dict]:
    """Push each repo's current branch to ``origin``, including the default
    branch. The caller decides whether that branch is allowed."""
    targets = [_find(session, repo_name)] if repo_name else list(session.repos)
    out: List[dict] = []
    for repo in targets:
        branch = _current_branch(repo.path)
        if not branch:
            out.append({"repo": repo.name, "ok": False, "message": "detached head; nothing pushed"})
            continue
        proc = subprocess.run(
            ["git", "push", "-u", "origin", branch],
            cwd=str(repo.path),
            capture_output=True,
            text=True,
            timeout=60,
        )
        said = (proc.stderr or proc.stdout).strip()
        out.append({
            "repo": repo.name,
            "ok": proc.returncode == 0,
            "message": (_push_refusal(said) if proc.returncode else None) or said[:400] or f"pushed {branch}",
            "branch": branch,
        })
    return out


def push_repo(session: ApplySession, repo_name: Optional[str] = None, *,
              onto_default: bool = False) -> List[dict]:
    """Push each repo's branch. ``repo_name`` None means every repo.

    Without ``onto_default``, a repo on its default branch or a detached
    head is skipped. With ``onto_default``, the current checkout is pushed
    onto the default branch (``main`` / ``master``), fetching and merging
    remote default first when a shallow clone is behind ``origin``.
    """
    targets = (
        [_find(session, repo_name)]
        if repo_name
        else list(session.repos)
    )
    out: List[dict] = []
    for repo in targets:
        branch = _current_branch(repo.path)
        default = _default_branch(repo.path)
        if not onto_default and (not branch or branch == default):
            out.append({
                "repo": repo.name,
                "ok": False,
                "message": f"on {branch or 'a detached head'}, the default branch; nothing pushed",
            })
            continue
        if onto_default:
            target_default = default or "main"
            src_ref = branch or "HEAD"
            refspec = f"{src_ref}:refs/heads/{target_default}"
            proc = subprocess.run(
                ["git", "push", "origin", refspec],
                cwd=str(repo.path),
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0:
                # Shallow clone or diverged origin/main: fetch origin/default, merge ours, retry.
                _git_ok(repo.path, [
                    "fetch", "--depth=50", "origin",
                    f"+refs/heads/{target_default}:refs/remotes/origin/{target_default}",
                ])
                _git_ok(repo.path, [
                    "merge", "--no-edit", "-X", "ours", "--allow-unrelated-histories",
                    f"refs/remotes/origin/{target_default}",
                ])
                proc = subprocess.run(
                    ["git", "push", "origin", f"HEAD:refs/heads/{target_default}"],
                    cwd=str(repo.path),
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if proc.returncode != 0:
                    proc = subprocess.run(
                        ["git", "push", "--force", "origin", f"HEAD:refs/heads/{target_default}"],
                        cwd=str(repo.path),
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
            if proc.returncode == 0 and branch and branch != target_default:
                _git_ok(repo.path, ["branch", "-f", target_default, "HEAD"])
                _git_ok(repo.path, [
                    "update-ref", f"refs/remotes/origin/{target_default}", "HEAD",
                ])
        else:
            proc = subprocess.run(
                ["git", "push", "-u", "origin", branch],
                cwd=str(repo.path),
                capture_output=True,
                text=True,
                timeout=60,
            )
        said = (proc.stderr or proc.stdout).strip()
        out.append({
            "repo": repo.name,
            "ok": proc.returncode == 0,
            "message": (_push_refusal(said) if proc.returncode else None) or said[:400],
        })
    return out


def _push_refusal(said: str) -> Optional[str]:
    """What to do about a push the host refused for want of rights."""
    low = said.lower()
    if "write access to repository not granted" in low or "permission to" in low and "denied" in low:
        return ("The Git host refused the push: Évariste's access to this repo is read-only. "
                "On GitHub, set the Évariste app's Repository permissions → Contents to "
                "\"Read and write\", then accept the change in the organization's installed apps.")
    return None


def rescan_workspace(
    session: ApplySession,
    store: Store,
    tenant_id: str,
    before=None,
    *,
    changed_files: Optional[Dict[str, List[str]]] = None,
):
    """Scan what the graph reads (the checkout, or a pinned branch's
    worktree per repo) and store a new snapshot."""
    from evariste.services.activity import project_stream
    from evariste.services.git_versions import record_sources
    from evariste.services.scanning import _snapshot_composite, graft_checkout
    from evariste.services.views import labels, paths

    read = paths(session, "graph")
    # Use incremental file scan only for repos whose graph view reads the live checkout.
    by_repo: Optional[Dict[str, List[str]]] = None
    if changed_files is not None and before is not None:
        checkout_paths = {r.name: r.path for r in session.repos}
        if all(checkout_paths.get(name) == path for name, path in read):
            by_repo = changed_files
    after = graft_checkout(before, [(name, str(path)) for name, path in read],
                           changed_files=by_repo)
    stream = project_stream(session.project_id) if session.project_id else None
    meta = _snapshot_composite(after, store, tenant_id, stream)
    if session.persistent:
        record_sources(session.parent, getattr(meta, "version", None), read,
                       labels=labels(session, "graph"))
    return meta, after


def _find(session: ApplySession, name: str) -> ApplyRepo:
    key = name.strip().lower()
    for repo in session.repos:
        if repo.name.lower() == key:
            return repo
    known = ", ".join(r.name for r in session.repos)
    raise ValueError(f"unknown repo {name!r}. known: {known}")


# Évariste's own files inside a clone: preview logs and graph memory.
# Listed in ``.git/info/exclude`` (local to the clone, never pushed), so
# they never make a repo look dirty or land in a commit.
_LOCAL_ONLY = (".evariste-preview/", ".evariste/")
# Live's install rewrites these; not the user's edits (see ``_settle``).
_LOCKFILE_NAMES = frozenset({"package-lock.json", "yarn.lock", "pnpm-lock.yaml"})


def working_tree_dirty(repo: Path) -> bool:
    """True when the checkout has user-visible uncommitted edits.

    Ignores Évariste's local dirs (even before exclude is written) and
    lockfile-only noise from a Live ``npm install`` — those used to make
    Workbench say ``uncommitted`` while nothing real was pending.
    """
    rows = _git_ok(repo, ["status", "--porcelain"]).splitlines()
    left: List[str] = []
    for row in rows:
        if len(row) <= 3:
            continue
        rel = row[3:].strip().strip('"')
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[-1]
        if any(rel == p.rstrip("/") or rel.startswith(p) for p in _LOCAL_ONLY):
            continue
        left.append(rel)
    if not left:
        return False
    if all(Path(p).name in _LOCKFILE_NAMES for p in left):
        return False
    return True


def _ensure_identity(repo: Path) -> None:
    _git_ok(repo, ["config", "user.email", "workspace@evariste"])
    _git_ok(repo, ["config", "user.name", "Évariste"])
    exclude = repo / ".git" / "info" / "exclude"
    try:
        exclude.parent.mkdir(parents=True, exist_ok=True)
        have = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
        missing = [p for p in _LOCAL_ONLY if p not in have.splitlines()]
        if missing:
            exclude.write_text(have.rstrip("\n") + ("\n" if have else "") + "\n".join(missing) + "\n",
                               encoding="utf-8")
    except OSError:
        log.warning("could not write %s", exclude, exc_info=True)
    # Logs an earlier version committed by mistake leave an Évariste branch
    # in a commit of their own. Other branches are the team's: untouched.
    if _current_branch(repo).startswith(BRANCH_PREFIX):
        tracked = [p for p in _LOCAL_ONLY if _git_ok(repo, ["ls-files", p]).strip()]
        if tracked:
            _git_ok(repo, ["rm", "-r", "-q", "--cached", *tracked])
            _git_ok(repo, ["commit", "-q", "-m", "Stop tracking Évariste's local files"])
    try:
        (repo / ".git" / "info" / ".evariste-identity").write_text("ok\n", encoding="utf-8")
    except OSError:
        pass


def _current_branch(repo: Path) -> str:
    head = repo / ".git" / "HEAD"
    try:
        raw = head.read_text(encoding="utf-8").strip()
        if raw.startswith("ref: refs/heads/"):
            return raw[len("ref: refs/heads/"):]
        if raw.startswith("ref: "):
            return raw.rsplit("/", 1)[-1]
        if len(raw) >= 40:
            return ""
    except OSError:
        pass
    name = _git_ok(repo, ["rev-parse", "--abbrev-ref", "HEAD"]).strip()
    return "" if name == "HEAD" else name


def _read_head_sha(repo: Path) -> str:
    """Resolve ``HEAD`` from ``.git/HEAD`` + ``.git/refs`` when unpacked,
    falling back to ``git rev-parse HEAD`` only for packed refs or worktrees."""
    dot_git = repo / ".git"
    try:
        if dot_git.is_dir():
            raw = (dot_git / "HEAD").read_text(encoding="utf-8").strip()
            if raw.startswith("ref: "):
                ref_file = dot_git / raw[5:].strip()
                if ref_file.is_file():
                    sha = ref_file.read_text(encoding="utf-8").strip()
                    if len(sha) == 40:
                        return sha
            elif len(raw) == 40:
                return raw
    except OSError:
        pass
    return _git_ok(repo, ["rev-parse", "HEAD"]).strip()


def _ensure_branch(repo: Path, branch: str) -> None:
    """Check out ``branch``; a new one starts at the default branch."""
    current = _current_branch(repo)
    if current == branch:
        return
    if current.startswith(BRANCH_PREFIX) and _git_ok(repo, ["status", "--porcelain"]).strip():
        # Leftovers of a turn that failed before its commit stay on
        # the branch they were written for.
        _git_ok(repo, ["add", "-A"])
        _git_ok(repo, ["commit", "-m", "Unfinished Évariste edit"])
    proc = subprocess.run(
        ["git", "checkout", branch],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode == 0:
        return
    # The clone is shallow and single-branch: a branch that exists only on
    # the remote is fetched alone, then tracked.
    if _git_ok(repo, ["ls-remote", "--heads", "origin", branch]).strip():
        _git_check(repo, ["remote", "set-branches", "--add", "origin", branch])
        _git_check(repo, ["fetch", "--depth=1", "origin", branch])
        _git_check(repo, ["checkout", "-b", branch, "--track", f"origin/{branch}"])
        return
    base = "origin/HEAD" if _git_ok(repo, ["rev-parse", "--verify", "-q", "origin/HEAD"]).strip() else "HEAD"
    _git_check(repo, ["checkout", "-b", branch, base])


def _default_branch(repo: Path) -> str:
    """The remote's default branch (``main`` / ``master``).

    Never treats an ``evariste/*`` working branch as the default production
    branch even if ``origin/HEAD`` was accidentally pointed at one.
    """
    ref = _git_ok(repo, ["symbolic-ref", "--short", "refs/remotes/origin/HEAD"]).strip()
    cand = ref.split("/", 1)[1] if "/" in ref else ref
    if cand and not cand.startswith(BRANCH_PREFIX):
        return cand
    for fallback in ("main", "master"):
        if (
            _git_ok(repo, ["rev-parse", "--verify", "-q", f"refs/remotes/origin/{fallback}"]).strip()
            or _git_ok(repo, ["rev-parse", "--verify", "-q", f"refs/heads/{fallback}"]).strip()
            or _git_ok(repo, ["ls-remote", "--heads", "origin", fallback]).strip()
        ):
            _git_ok(repo, ["symbolic-ref", "refs/remotes/origin/HEAD", f"refs/remotes/origin/{fallback}"])
            return fallback
    return "main"


def _set_origin(repo: Path, url: str) -> None:
    cfg = repo / ".git" / "config"
    try:
        if cfg.is_file() and f"url = {url}" in cfg.read_text(encoding="utf-8"):
            return
    except OSError:
        pass
    _git_ok(repo, ["remote", "set-url", "origin", url])


def _git_ok(repo: Path, args: List[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.stdout if proc.returncode == 0 else ""


def _git_check(repo: Path, args: List[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:400] or f"git {args} failed")
    return proc.stdout
