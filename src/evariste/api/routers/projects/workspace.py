"""A project's workspace: checkout heads, branches, files, revert, and push."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Response

from evariste.api.deps import _get_store
from evariste.api.routers.projects.preview import (  # noqa: F401
    _LIVE_COOKIE,
    _OUR_COOKIES,
    _PROXY_COOL_STEPS,
    _PROXY_COOL_UNTIL,
    _PROXY_FAILS,
    _building_page,
    _clear_live_cookie,
    _live_cookie_path,
    _no_frontend_page,
    _offline_preview_page,
    _preview_apps,
    _proxy_client,
    _proxy_cooling,
    _proxy_key,
    _proxy_record_fail,
    _proxy_record_ok,
    _set_live_cookie,
    serve_live_proxy,
)
from evariste.repositories import Store
from evariste.schemas.ask import RepoRevision
from evariste.schemas.workspace import (
    BranchList,
    FileList,
    PushBody,
    RepoBranchList,
    RevertBody,
    WorkspaceRepoState,
    WorkspaceState,
)

log = logging.getLogger(__name__)

router = APIRouter(prefix="/user", tags=["user"])


def _require_workspace(project_id: str, store: Store):
    from evariste.services.repo_workspace import ensure_workspace
    session = ensure_workspace(project_id=project_id, store=store)
    if session is None:
        raise HTTPException(
            status_code=409,
            detail="No cloneable repos. Connect GitHub or local disk.",
        )
    return session


@router.get("/projects/{project_id}/workspace", response_model=WorkspaceState)
def get_workspace(
    project_id: str,
    response: Response,
    store: Store = Depends(_get_store),
) -> WorkspaceState:
    """Heads and history for every repo in the workspace checkout."""
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.preview import current as preview_current
    from evariste.services.preview import failures as preview_failures
    from evariste.services.preview import resume_if_killed_by_deploy
    from evariste.services.repo_workspace import ensure_workspace, heads
    session = ensure_workspace(project_id=project_id, store=store)
    preview = preview_current(project_id)
    if preview is None:
        preview = resume_if_killed_by_deploy(store, project_id)
    preview_hash = store.projects.ensure_preview_hash(project_id)
    if preview is not None and preview.auth_token and preview_hash:
        _set_live_cookie(response, preview.auth_token, preview_hash=preview_hash)
    apps = _preview_apps(preview, preview_hash=preview_hash, project_id=project_id)
    live_fails = [f"{a.repo}: {a.log.splitlines()[0]}" for a in apps if a.failed and a.log]
    preview_errors = live_fails if live_fails else (
        [] if preview else preview_failures(project_id)
    )
    framed = preview is not None and any(not s.native for s in preview.services)
    public = (
        f"/p/{preview_hash}/" if preview_hash
        else f"/user/projects/{project_id}/live/"
    )
    preview_url = (
        next((a.url for a in apps if a.url and a.running and a.ready), None)
        or next((a.url for a in apps if a.url), None)
        or (public if (framed or preview_hash) else None)
    )
    if session is None:
        return WorkspaceState(
            preview_running=preview is not None,
            preview_url=preview_url,
            preview_hash=preview_hash,
            preview_errors=preview_errors,
            preview_apps=apps,
        )
    rows = []
    for head in heads(session):
        history = [
            RepoRevision(repo=r.repo_name, sha=r.sha, message=r.message)
            for r in store.revisions.list(project_id, repo_name=head.name, limit=20)
        ]
        rows.append(WorkspaceRepoState(
            name=head.name,
            sha=head.sha,
            branch=head.branch,
            dirty=head.dirty,
            history=history,
        ))
    return WorkspaceState(
        branch=session.branch,
        repos=rows,
        preview_running=preview is not None,
        preview_url=preview_url,
        preview_hash=preview_hash,
        preview_errors=preview_errors,
        preview_apps=apps,
    )


@router.get("/projects/{project_id}/workspace/branches", response_model=BranchList)
def get_workspace_branches(
    project_id: str,
    refresh: bool = Query(default=False),
    store: Store = Depends(_get_store),
) -> BranchList:
    """Every repo's branches for the chat's branch picker."""
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.repo_workspace import list_branches
    session = _require_workspace(project_id, store)
    return BranchList(repos=[
        RepoBranchList(repo=b.name, current=b.current, default=b.default,
                       local=b.local, remote=b.remote)
        for b in list_branches(session, refresh=refresh)
    ])


@router.get("/projects/{project_id}/workspace/files", response_model=FileList)
def get_workspace_files(
    project_id: str,
    q: str = Query(default="", max_length=200),
    limit: int = Query(default=50, ge=1, le=200),
    store: Store = Depends(_get_store),
) -> FileList:
    """Tracked files in the checkout matching ``q``, to join to a chat turn."""
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.repo_workspace import list_files
    session = _require_workspace(project_id, store)
    return FileList(files=list_files(session, q, limit))


@router.post("/projects/{project_id}/workspace/revert", response_model=WorkspaceState)
def revert_workspace(
    project_id: str,
    body: RevertBody,
    response: Response,
    store: Store = Depends(_get_store),
) -> WorkspaceState:
    """Reset one repo to a previous chat commit. Other repos stay."""
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.repo_workspace import rescan_workspace, revert_repo
    session = _require_workspace(project_id, store)
    try:
        revert_repo(session, body.repo, body.sha)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        rescan_workspace(session, store)
    except Exception:
        log.exception("rescan after revert failed for %s", project_id)
    return get_workspace(project_id, response, store)


@router.post("/projects/{project_id}/workspace/push")
def push_workspace(
    project_id: str,
    body: PushBody,
    store: Store = Depends(_get_store),
) -> dict:
    """Push the Évariste branch."""
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    from evariste.services.repo_workspace import commit_session, current_branches, push_repo
    session = _require_workspace(project_id, store)
    try:
        on_branch = []
        for name, branch, default in current_branches(session, body.repo):
            if branch and (body.onto_default or branch != default):
                on_branch.append(name)
        committed = commit_session(session, "Uncommitted changes, committed on push",
                                   store=store, only=on_branch) if on_branch else []
        if body.onto_default:
            try:
                push_repo(session, body.repo, onto_default=False)
            except Exception:
                pass
        results = push_repo(session, body.repo, onto_default=body.onto_default)
        for r in results:
            r["committed"] = any(c["repo"] == r["repo"] for c in committed)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": all(r["ok"] for r in results), "repos": results}
