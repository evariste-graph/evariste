"""A project's git versions: branches per repo, and which branch the chat, the graph and Live are on."""

from __future__ import annotations

import logging
import threading
from typing import Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from evariste.api.deps import _get_store
from evariste.repositories import Store
from evariste.schemas.workspace import (
    GitBranch,
    GitCheck,
    GitCommit,
    GitCommitBody,
    GitFile,
    GitMove,
    GitMoveRepo,
    GitMoveResult,
    GitRepoBody,
    GitSide,
    GitState,
    GitView,
    RepoGit,
)
from evariste.services.project_graph import graph_with_memory, project_snapshot_version

log = logging.getLogger(__name__)

router = APIRouter(prefix="/user", tags=["user"])


def _session(project_id: str, store: Store):
    from evariste.api.routers.projects.workspace import _require_workspace
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    return _require_workspace(project_id, store)


def _targets(session, repo: Optional[str]):
    from evariste.services.repo_workspace import _find
    try:
        return [_find(session, repo)] if repo else list(session.repos)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _state(session, store: Store, project_id: str, *, refresh: bool = False) -> GitState:
    from evariste.services.git_versions import changes, graph_sources, versions
    from evariste.services.preview import current as preview_current
    from evariste.services.views import pins

    version = project_snapshot_version(store, project_id)
    built = graph_sources(session.parent, version)
    pinned = pins(session.parent)
    defaults = {r.name: r.default_branch or "" for r in store.repos.list_for_project(project_id)}
    preview = preview_current(project_id)
    served = {s.repo: s for s in preview.services} if preview else {}
    rows: List[RepoGit] = []
    for repo in session.repos:
        rv = versions(repo.path, repo.name, refresh=refresh)
        src = built.get(repo.name)
        graph = (GitSide(branch=src.get("branch", ""), sha=src.get("sha", ""), source="checkout") if src
                 else GitSide(branch=defaults.get(repo.name, "") or rv.default, source="import") if version
                 else None)
        app = served.get(repo.name)
        files = [GitFile(status=status, path=rel) for status, rel in changes(repo.path)]
        rows.append(RepoGit(
            repo=rv.repo, current=rv.current, default=rv.default, sha=rv.sha,
            dirty=bool(files),
            changes=files,
            fetched_at=rv.fetched_at,
            branches=[GitBranch(
                name=b.name, current=b.current, local=b.local, remote=b.remote,
                ahead=b.ahead, behind=b.behind,
                commits=[GitCommit(sha=c.sha, subject=c.subject, author=c.author, at=c.at, evariste=c.evariste)
                         for c in b.commits],
            ) for b in rv.branches],
            graph=graph,
            preview=GitSide(branch=app.branch, sha=app.sha) if app else None,
            graph_pin=pinned["graph"].get(repo.name),
            live_pin=pinned["live"].get(repo.name),
        ))
    return GitState(repos=rows, graph_version=version)


@router.get("/projects/{project_id}/git", response_model=GitState)
def get_git(
    project_id: str,
    refresh: bool = Query(default=False),
    store: Store = Depends(_get_store),
) -> GitState:
    """Each repo's branches as last fetched and the branch the chat, the graph, and Live are on."""
    from evariste.services.repo_workspace import clear_clone_failures, ensure_workspace

    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    if refresh:
        clear_clone_failures(project_id)
    session = ensure_workspace(project_id=project_id, store=store)
    if session is None:
        version = project_snapshot_version(store, project_id)
        return GitState(repos=[], graph_version=version, graph_drawing=False)
    drawing = _draw_if_behind(project_id, store, session)
    return _state(session, store, project_id, refresh=refresh).model_copy(
        update={"graph_drawing": drawing})


_drawing: set[str] = set()
_draw_failed: Dict[str, Dict[str, str]] = {}
_drawing_lock = threading.Lock()


def _draw_if_behind(project_id: str, store: Store, session) -> bool:
    """Redraw a graph in the background when its commits moved ahead of the last scan."""
    from evariste.services.views import fingerprint

    if project_id in _drawing:
        return True
    if not session.persistent or not _graph_behind(session, store, project_id):
        return False
    code = fingerprint(session, "graph")
    with _drawing_lock:
        if project_id in _drawing or _draw_failed.get(project_id) == code:
            return project_id in _drawing
        _drawing.add(project_id)

    def draw() -> None:
        from evariste.services.repo_workspace import rescan_workspace
        try:
            before, _tags, _version, _anns = graph_with_memory(store, project_id)
            rescan_workspace(session, store, before=before)
            _draw_failed.pop(project_id, None)
        except Exception:
            log.exception("graph redraw for %s failed", project_id)
            _draw_failed[project_id] = code
        finally:
            with _drawing_lock:
                _drawing.discard(project_id)

    threading.Thread(target=draw, name=f"graph-draw-{project_id}", daemon=True).start()
    return True


@router.post("/projects/{project_id}/git/switch", response_model=GitMoveResult)
def git_switch(
    project_id: str,
    body: GitMove,
    store: Store = Depends(_get_store),
) -> GitMoveResult:
    """Put ``views`` of one repo or all on ``branch``."""
    if not body.branch:
        raise HTTPException(status_code=422, detail="branch is required")
    session = _session(project_id, store)
    targets = _targets(session, body.repo)
    return _apply(project_id, store, session, lambda: _switch(session, targets, body), targets)


@router.post("/projects/{project_id}/git/pull", response_model=GitMoveResult)
def git_pull(
    project_id: str,
    body: GitMove,
    store: Store = Depends(_get_store),
) -> GitMoveResult:
    """Bring each repo's branches to the remote's latest."""
    session = _session(project_id, store)
    targets = _targets(session, body.repo)
    return _apply(project_id, store, session, lambda: _pull(session, targets), targets)


@router.post("/projects/{project_id}/git/commit", response_model=GitMoveResult)
def git_commit(
    project_id: str,
    body: GitCommitBody,
    store: Store = Depends(_get_store),
) -> GitMoveResult:
    """Commit uncommitted edits in one repo or every repo, with ``message``."""
    from evariste.services.repo_workspace import _current_branch, commit_session

    session = _session(project_id, store)
    targets = _targets(session, body.repo)

    def go() -> List[GitMoveRepo]:
        names = [repo.name for repo in targets]
        made = {row["repo"]: row for row in commit_session(
            session, body.message, store=store, only=names, limit=200)}
        out: List[GitMoveRepo] = []
        for repo in targets:
            branch = _current_branch(repo.path)
            hit = made.get(repo.name)
            if hit:
                out.append(GitMoveRepo(repo=repo.name, ok=True, message=hit["message"],
                                       sha=hit["sha"], branch=branch))
            else:
                out.append(GitMoveRepo(repo=repo.name, ok=True, message="Nothing to commit",
                                       branch=branch))
        return out

    return _apply(project_id, store, session, go, targets)


@router.post("/projects/{project_id}/git/push", response_model=GitMoveResult)
def git_push(
    project_id: str,
    body: GitRepoBody,
    store: Store = Depends(_get_store),
) -> GitMoveResult:
    """Push each repo's current branch to origin."""
    from evariste.services.repo_workspace import _current_branch, push_head

    session = _session(project_id, store)
    targets = _targets(session, body.repo)

    def go() -> List[GitMoveRepo]:
        pushed = {row["repo"]: row for row in push_head(session, body.repo)}
        return [GitMoveRepo(repo=repo.name, ok=bool(pushed[repo.name]["ok"]),
                            message=str(pushed[repo.name]["message"]),
                            branch=_current_branch(repo.path))
                for repo in targets]

    return _apply(project_id, store, session, go, targets)


@router.post("/projects/{project_id}/git/discard", response_model=GitMoveResult)
def git_discard(
    project_id: str,
    body: GitRepoBody,
    store: Store = Depends(_get_store),
) -> GitMoveResult:
    """Throw away uncommitted edits. Tracked files return to HEAD; new files go."""
    from evariste.services.git_versions import discard
    from evariste.services.repo_workspace import _current_branch

    session = _session(project_id, store)
    targets = _targets(session, body.repo)

    def go() -> List[GitMoveRepo]:
        out: List[GitMoveRepo] = []
        for repo in targets:
            discard(repo.path)
            out.append(GitMoveRepo(repo=repo.name, ok=True, message="Discarded uncommitted changes",
                                   branch=_current_branch(repo.path)))
        return out

    return _apply(project_id, store, session, go, targets)


@router.post("/projects/{project_id}/git/view", response_model=GitMoveResult)
def git_view(
    project_id: str,
    body: GitView,
    store: Store = Depends(_get_store),
) -> GitMoveResult:
    """Show another branch in the graph or in Live, or follow the chat again."""
    session = _session(project_id, store)
    targets = _targets(session, body.repo)
    return _apply(project_id, store, session, lambda: _view(session, targets, body), targets)


def _row(repo, ok: bool, message: str) -> GitMoveRepo:
    from evariste.services.repo_workspace import _current_branch, _git_ok
    return GitMoveRepo(repo=repo.name, ok=ok, message=message, branch=_current_branch(repo.path),
                       sha=_git_ok(repo.path, ["rev-parse", "HEAD"]).strip())


def _switch(session, targets, body: GitMove) -> List[GitMoveRepo]:
    from evariste.services.git_versions import switch
    from evariste.services.repo_workspace import _current_branch
    from evariste.services.views import pin, pins

    rows = []
    for repo in targets:
        was = _current_branch(repo.path)
        ok, message = True, ""
        if "chat" in body.views:
            ok, message = switch(repo.path, body.branch, create=body.create)
            repo.branch = _current_branch(repo.path)
        followed = pins(session.parent)
        for view in ("graph", "live"):
            if view in body.views:
                vok, vmsg = pin(session.parent, view, repo.name, repo.path, body.branch)
                if not vok:
                    ok, message = False, vmsg
                elif not message:
                    message = vmsg
            elif repo.name not in followed[view] and was and was != repo.branch:
                pin(session.parent, view, repo.name, repo.path, was)
        rows.append(_row(repo, ok, message))
    return rows


def _pull(session, targets) -> List[GitMoveRepo]:
    from evariste.services.git_versions import FETCH_DEPTH, pull
    from evariste.services.repo_workspace import _git_ok
    from evariste.services.views import pins

    pinned = pins(session.parent)
    rows = []
    for repo in targets:
        ok, message = pull(repo.path)
        for view in ("graph", "live"):
            branch = pinned[view].get(repo.name)
            if branch:
                _git_ok(repo.path, ["fetch", f"--depth={FETCH_DEPTH}", "origin",
                                    f"+refs/heads/{branch}:refs/remotes/origin/{branch}"])
        rows.append(_row(repo, ok, message))
    return rows


def _view(session, targets, body: GitView) -> List[GitMoveRepo]:
    from evariste.services.views import pin
    return [_row(repo, *pin(session.parent, body.view, repo.name, repo.path, body.branch))
            for repo in targets]


def _apply(project_id: str, store: Store, session,
           change: Callable[[], List[GitMoveRepo]], targets) -> GitMoveResult:
    """Run ``change`` on ``targets``, rebuild the graph if needed, and restart moved Live apps."""
    from evariste.services.git_versions import validate
    from evariste.services.repo_workspace import rescan_workspace
    from evariste.services.views import fingerprint

    names = [r.name for r in targets]
    graph_was, live_was = fingerprint(session, "graph"), fingerprint(session, "live", only=[])
    rows = change()
    check: Optional[GitCheck] = None
    rebuilt = restarted = False
    graph = None
    if fingerprint(session, "graph") != graph_was or _graph_behind(session, store, project_id):
        before, _tags, _version, _anns = graph_with_memory(store, project_id)
        graph = before
        try:
            meta, graph = rescan_workspace(session, store, before=before)
            check = GitCheck(**validate(before, graph), version=getattr(meta, "version", None))
            rebuilt = True
        except Exception:
            log.exception("graph rebuild after git change failed for %s", project_id)
    live_now = fingerprint(session, "live", only=names)
    moved = [n for n, fp in live_now.items() if fp != live_was.get(n)]
    if moved:
        if graph is None:
            graph, _tags, _version, _anns = graph_with_memory(store, project_id)
        restarted = _restart_preview(project_id, store, session, graph, moved)
    return GitMoveResult(
        repos=rows, check=check, graph_rebuilt=rebuilt, preview_restarted=restarted,
        state=_state(session, store, project_id),
    )


def _graph_behind(session, store: Store, project_id: str) -> bool:
    """True when the graph snapshot does not match the commits currently checked out."""
    from evariste.services.git_versions import graph_sources
    from evariste.services.repo_workspace import _read_head_sha
    from evariste.services.views import paths

    version = project_snapshot_version(store, project_id)
    built = graph_sources(session.parent, version)
    return any((built.get(name) or {}).get("sha") != _read_head_sha(path)
               for name, path in paths(session, "graph"))


def _restart_preview(project_id: str, store: Store, session, graph,
                     repos: List[str]) -> bool:
    """Restart running Live apps whose code moved."""
    from evariste.services.preview import current
    from evariste.services.views import run_live

    preview = current(project_id)
    running = {s.repo for s in preview.services} if preview is not None else set()
    repos = [r for r in repos if r in running]
    if not repos:
        return False
    try:
        run_live(session, store, project_id, graph, repos)
    except Exception:
        log.exception("Live restart after git change failed for %s", project_id)
        return False
    return True
