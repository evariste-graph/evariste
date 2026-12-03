"""Branches and versions of a project's checkout, and keeping them in step.

Three things can each sit on a different version of a repo: the
checkout the chat edits, the graph (the last scan) and the live
preview (which runs the checkout). This module says where each one
is, fetches what the remote has, and moves the checkout, one repo or
all of them, to a branch or to the remote's latest. After a move the
caller rebuilds the graph and checks the frontends still reach a
route (:func:`validate`), so a switch is never blind.

The clones are shallow: fetching keeps ``FETCH_DEPTH`` commits per
branch, plenty for "what changed lately" and for fast-forwards.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evariste.services.repo_workspace import (
    _LOCAL_ONLY,
    _current_branch,
    _default_branch,
    _ensure_branch,
    _ensure_identity,
    _git_check,
    _git_ok,
    working_tree_dirty,
)

log = logging.getLogger(__name__)

FETCH_DEPTH = 40
# Branches shown per repo, most recent first.
MAX_BRANCHES = 30
COMMITS_PER_BRANCH = 12
SOURCES_FILE = ".graph-sources.json"

_LOCKFILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml"}
# Per checkout: the refs it was read at, and what was read.
_CACHE: Dict[str, Tuple[str, "RepoVersions"]] = {}
_SEP = "\x1f"


@dataclass
class Commit:
    sha: str
    subject: str
    author: str
    at: int
    evariste: bool = False


@dataclass
class Branch:
    name: str
    current: bool = False
    local: bool = False
    remote: bool = False
    # Commits on this machine not on the remote, and the reverse.
    ahead: int = 0
    behind: int = 0
    commits: List[Commit] = field(default_factory=list)

    @property
    def tip(self) -> Optional[Commit]:
        return self.commits[0] if self.commits else None


@dataclass
class RepoVersions:
    repo: str
    current: str
    default: str
    sha: str
    dirty: bool
    fetched_at: Optional[float]
    branches: List[Branch] = field(default_factory=list)


def fetched_at(path: Path) -> Optional[float]:
    """When the remote was last fetched; git rewrites ``FETCH_HEAD`` on
    each fetch, so this survives restarts."""
    try:
        return (path / ".git" / "FETCH_HEAD").stat().st_mtime
    except OSError:
        return None


def fetch(path: Path) -> None:
    """Fetch every branch head of ``origin`` (shallow). A failed fetch
    leaves the last known remote refs, and ``fetched_at`` says how old
    they are."""
    try:
        _git_check(path, ["fetch", "--prune", f"--depth={FETCH_DEPTH}", "origin",
                          "+refs/heads/*:refs/remotes/origin/*"])
    except RuntimeError as exc:
        log.warning("fetch failed in %s: %s", path, exc)


def _commits(path: Path, ref: str, limit: int) -> List[Commit]:
    out = _git_ok(path, ["log", f"-n{limit}", f"--format=%H{_SEP}%s{_SEP}%an{_SEP}%ct", ref, "--"])
    rows = []
    for line in out.splitlines():
        parts = line.split(_SEP)
        if len(parts) != 4:
            continue
        sha, subject, author, at = parts
        rows.append(Commit(sha=sha, subject=subject, author=author, at=int(at or 0),
                           evariste=author == "Évariste"))
    return rows


def changes(path: Path) -> List[Tuple[str, str]]:
    """Uncommitted ``(status, path)`` rows, leaving out Évariste's own
    local files (clones made before they were excluded still list them)."""
    rows = _git_ok(path, ["status", "--porcelain"]).splitlines()
    out: List[Tuple[str, str]] = []
    for row in rows:
        if len(row) <= 3:
            continue
        rel = row[3:].strip().strip('"')
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[-1]
        if any(rel == p.rstrip("/") or rel.startswith(p) for p in _LOCAL_ONLY):
            continue
        out.append((row[:2].strip() or "M", rel))
    return out


def _changes(path: Path) -> List[str]:
    """Uncommitted paths. Same filter as :func:`changes`."""
    return [path_ for _status, path_ in changes(path)]


def discard(path: Path) -> None:
    """Throw away uncommitted edits: tracked files go back to HEAD, and
    new files are removed. Évariste's local directories stay."""
    from evariste.services.repo_workspace import _clear_stale_git_locks, _HEADS_CACHE
    _clear_stale_git_locks(path)
    _git_ok(path, ["reset", "--hard", "HEAD"])
    _git_ok(path, ["clean", "-fd", "-e", ".evariste", "-e", ".evariste-preview"])
    _HEADS_CACHE.pop(str(path), None)


def _settle(path: Path) -> List[str]:
    """Make the checkout ready to move and return what still blocks it.
    A lockfile alone is what the preview's install rewrote, so it goes
    back to the committed one; the next install writes it again."""
    _ensure_identity(path)
    left = _changes(path)
    if left and all(Path(p).name in _LOCKFILES for p in left):
        _git_ok(path, ["checkout", "--", *left])
        log.info("restored %s in %s before moving", left, path)
        left = _changes(path)
    return left


def _count(path: Path, spec: str) -> int:
    try:
        return int(_git_ok(path, ["rev-list", "--count", spec]).strip() or 0)
    except ValueError:
        return 0


def versions(path: Path, name: str, *, refresh: bool = False) -> RepoVersions:
    """One repo: its branches here and on the remote, newest first, each
    with its last commits and how far it is from its remote twin.

    The remote is fetched only with ``refresh`` or when it never was;
    otherwise this reads the refs already on disk. Branch lists are
    cached until a ref or HEAD moves."""
    if refresh or fetched_at(path) is None:
        fetch(path)
    cur = _current_branch(path)
    # ``origin/HEAD`` is a pointer the default-branch lookup may write, not a branch.
    refs_out = "\n".join(
        line for line in _git_ok(path, ["for-each-ref", "--format=%(refname) %(objectname)",
                                        "refs/heads", "refs/remotes/origin"]).splitlines()
        if not line.startswith("refs/remotes/origin/HEAD "))
    head_sha = "" if cur else _git_ok(path, ["rev-parse", "HEAD"])
    stamp = f"{refs_out}\n{cur}\n{head_sha}"
    hit = _CACHE.get(str(path))
    if hit and hit[0] == stamp:
        rv = replace(hit[1], repo=name, dirty=working_tree_dirty(path), fetched_at=fetched_at(path))
    else:
        rv = _read_versions(path, name)
        _CACHE[str(path)] = (stamp, rv)
    return rv


def _read_versions(path: Path, name: str) -> RepoVersions:
    current = _current_branch(path)
    local = set(filter(None, _git_ok(path, ["for-each-ref", "--format=%(refname:short)", "refs/heads"]).splitlines()))
    remote = {r.split("/", 1)[1] for r in _git_ok(
        path, ["for-each-ref", "--format=%(refname:short)", "refs/remotes/origin"]).splitlines()
        if "/" in r and not r.endswith("/HEAD")}
    branches: List[Branch] = []
    for b in sorted(local | remote):
        ref = b if b in local else f"origin/{b}"
        row = Branch(name=b, current=b == current, local=b in local, remote=b in remote,
                     commits=_commits(path, ref, COMMITS_PER_BRANCH))
        if row.local and row.remote:
            row.ahead = _count(path, f"origin/{b}..{b}")
            row.behind = _count(path, f"{b}..origin/{b}")
        branches.append(row)
    branches.sort(key=lambda r: (not r.current, -(r.tip.at if r.tip else 0)))
    return RepoVersions(
        repo=name,
        current=current,
        default=_default_branch(path),
        sha=_git_ok(path, ["rev-parse", "HEAD"]).strip(),
        dirty=working_tree_dirty(path),
        fetched_at=fetched_at(path),
        branches=branches[:MAX_BRANCHES],
    )


def pull(path: Path) -> Tuple[bool, str]:
    """Bring the checked-out branch to the remote's latest, fast-forward
    only: local commits are never dropped or rewritten."""
    branch = _current_branch(path)
    if not branch:
        return False, "detached head; pick a branch first"
    if not _git_ok(path, ["ls-remote", "--heads", "origin", branch]).strip():
        return True, f"{branch} is not on the remote yet; nothing to pull"
    left = _settle(path)
    if left:
        return False, f"{branch} has uncommitted edits ({', '.join(left[:3])}); commit or revert them first"
    _git_ok(path, ["fetch", f"--depth={FETCH_DEPTH}", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}"])
    behind = _count(path, f"{branch}..origin/{branch}")
    if behind == 0:
        return True, f"{branch} is up to date"
    for attempt in range(2):
        try:
            _git_check(path, ["merge", "--ff-only", "-q", f"origin/{branch}"])
            return True, f"{branch}: {behind} new {'commit' if behind == 1 else 'commits'} from the remote"
        except RuntimeError as exc:
            if attempt == 0:
                # A shallow history may not reach the common commit yet.
                _git_ok(path, ["fetch", "--deepen=400", "origin", branch])
                continue
            ahead = _count(path, f"origin/{branch}..{branch}")
            log.info("pull refused in %s: %s", path, exc)
            return False, (f"{branch} has {ahead} local and {behind} remote "
                           f"{'commit' if behind == 1 else 'commits'} that diverged; push or revert first")
    return False, "pull failed"


def switch(path: Path, branch: str, *, create: bool = False) -> Tuple[bool, str]:
    """Check out ``branch`` here, from the remote when only it has it, then
    bring it to the remote's latest. ``create`` makes a new branch from
    the default one when no side has it."""
    branch = branch.strip()
    if not branch or branch.startswith("-") or ".." in branch or " " in branch:
        return False, f"invalid branch name {branch!r}"
    exists = bool(_git_ok(path, ["rev-parse", "--verify", "-q", f"refs/heads/{branch}"]).strip()) or bool(
        _git_ok(path, ["ls-remote", "--heads", "origin", branch]).strip())
    if not exists and not create:
        return False, f"no branch {branch} in this repo"
    left = _settle(path)
    if left and _current_branch(path) != branch:
        return False, f"uncommitted edits ({', '.join(left[:3])}); commit or revert them before switching"
    try:
        _ensure_branch(path, branch)
    except RuntimeError as exc:
        return False, str(exc)
    ok, note = pull(path)
    return True, note if ok else f"on {branch}; {note}"


# ─── Which version the graph was built from ──────────────────────────────
def record_sources(parent: Path, version: Optional[str], repos: List[Tuple[str, Path]],
                   *, labels: Optional[Dict[str, str]] = None) -> None:
    """Write which branch and commit of each repo the snapshot ``version``
    was scanned from, next to the checkout. ``labels`` names the branch of
    a detached worktree."""
    if not version:
        return
    data = {"version": version, "at": int(time.time()), "repos": {
        name: {"branch": (labels or {}).get(name) or _current_branch(path),
               "sha": _git_ok(path, ["rev-parse", "HEAD"]).strip()}
        for name, path in repos}}
    try:
        (parent / SOURCES_FILE).write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        log.warning("could not record graph sources in %s", parent, exc_info=True)


def graph_sources(parent: Path, version: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Per repo, the branch and commit the current graph came from, when
    the checkout built it. Empty for a graph from the first import."""
    try:
        data = json.loads((parent / SOURCES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not version or data.get("version") != version:
        return {}
    return data.get("repos") or {}


# ─── Évariste's check after a move ───────────────────────────────────────
def validate(before: Any, after: Any) -> Dict[str, Any]:
    """What the move changed in the graph, and whether every frontend call
    still reaches a route. ``before`` and ``after`` are graphs."""
    from evariste.analysis.mesh import _dangling_http_calls

    def size(g: Any) -> Dict[str, int]:
        nodes = getattr(g, "nodes", {}) or {}
        return {
            "nodes": len(nodes),
            "routes": sum(1 for n in nodes.values() if n.kind == "endpoint"),
            "calls": sum(1 for e in getattr(g, "edges", []) if e.kind == "calls_http"),
        }

    dangling = _dangling_http_calls(after) if after is not None else []
    was = {(d["from"], d["method"], d["url"]) for d in (_dangling_http_calls(before) if before is not None else [])}
    return {
        "before": size(before) if before is not None else None,
        "after": size(after) if after is not None else None,
        "unmatched": len(dangling),
        "new_unmatched": [
            {"from": d["from"], "repo": d["from_service"], "method": d["method"], "url": d["url"], "line": d["line"]}
            for d in dangling if (d["from"], d["method"], d["url"]) not in was
        ][:12],
    }
