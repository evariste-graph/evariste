"""``/user/projects`` CRUD, repo attach/detach, developments, savings log, rescan."""

from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import IntegrityError

from evariste.api.deps import _get_store
from evariste.repositories import Store
from evariste.schemas.project import (
    Development,
    ProjectCreate,
    ProjectDetail,
    ProjectListItem,
    ProjectPatch,
    ProjectRead,
    ProjectSavings,
    RepoRead,
    RescanRepoRow,
    RescanResponse,
    SavingsHistory,
    SavingsLogRow,
)
from evariste.services.activity import project_stream
from evariste.services.example_project import ensure_example_project
from evariste.services.local_workspace import ensure_local_project, is_local_mode
from evariste.services.savings_history import savings_history

log = logging.getLogger(__name__)

router = APIRouter(prefix="/user", tags=["user"])


@router.get("/projects", response_model=List[ProjectListItem])
def list_projects(
    store: Store = Depends(_get_store),
) -> List[ProjectListItem]:
    if is_local_mode():
        ensure_local_project(store)
    else:
        ensure_example_project(store)
    savings = store.savings.totals_by_project()
    return [
        ProjectListItem(**row, savings=ProjectSavings(**savings.get(row["id"], {})))
        for row in store.projects.list()
    ]


@router.get("/developments", response_model=List[Development])
def list_developments(
    limit: int = 8,
    store: Store = Depends(_get_store),
) -> List[Development]:
    """Newest code changes across projects, scan by scan."""
    from evariste.graph.diff import cached_diff, is_empty

    out: List[Development] = []
    for row in store.projects.list():
        snaps = store.snapshots.for_stream(project_stream(row["id"]), limit=6)
        for new, old in zip(snaps, snaps[1:]):
            diff = cached_diff(store, old.version, new.version)
            if diff is None or is_empty(diff):
                continue
            out.append(Development(
                project_id=row["id"], project_name=row["name"],
                version=new.version, at=new.uploaded_at, **diff,
            ))
    out.sort(key=lambda d: d.at, reverse=True)
    return out[: max(1, min(limit, 30))]


@router.get("/savings/history", response_model=SavingsHistory)
def get_savings_history(
    days: int = Query(default=30, ge=1, le=180),
    project_id: Optional[str] = None,
    store: Store = Depends(_get_store),
) -> SavingsHistory:
    """Daily graph savings next to what the same turns would have cost opening files."""
    return savings_history(store, days=days, project_id=project_id)


@router.get("/projects/{project_id}/savings/log", response_model=List[SavingsLogRow])
def project_savings_log(
    project_id: str,
    limit: int = 50,
    store: Store = Depends(_get_store),
) -> List[SavingsLogRow]:
    """Per-turn ledger of what the graph saved."""
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    rows = store.savings.list(project_id, limit=max(1, min(limit, 200)))
    return [SavingsLogRow(**{k: v for k, v in r.to_dict().items()
                             if k in SavingsLogRow.model_fields}) for r in rows]


@router.post("/projects", response_model=ProjectRead, status_code=201)
def create_project(
    body: ProjectCreate,
    store: Store = Depends(_get_store),
) -> ProjectRead:
    if is_local_mode():
        raise HTTPException(
            status_code=403,
            detail="Local mode runs as a single-project workspace",
        )
    try:
        project = store.projects.create(
            name=body.name,
            description=body.description,
        )
    except IntegrityError:
        raise HTTPException(
            status_code=409, detail="project name already exists",
        ) from None
    return ProjectRead(
        id=project.id,
        name=project.name,
        description=project.description,
        kind=project.kind,
        created_at=project.created_at,
        updated_at=project.updated_at,
        repo_count=0,
    )


@router.get("/projects/{project_id}", response_model=ProjectDetail)
def get_project(
    project_id: str,
    store: Store = Depends(_get_store),
) -> ProjectDetail:
    project = store.projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    repos = store.repos.list_for_project(project_id)
    totals = store.savings.totals(project_id)
    return ProjectDetail(
        id=project.id,
        name=project.name,
        description=project.description,
        kind=project.kind,
        created_at=project.created_at,
        updated_at=project.updated_at,
        repo_count=len(repos),
        repos=[RepoRead.model_validate(r, from_attributes=True) for r in repos],
        savings=ProjectSavings(**totals),
    )


@router.patch("/projects/{project_id}", response_model=ProjectRead)
def patch_project(
    project_id: str,
    body: ProjectPatch,
    store: Store = Depends(_get_store),
) -> ProjectRead:
    patch_data = body.model_dump(exclude_unset=True)
    if not patch_data:
        raise HTTPException(
            status_code=400,
            detail="provide name and/or description",
        )
    try:
        project = store.projects.update(project_id, **patch_data)
    except IntegrityError:
        raise HTTPException(
            status_code=409, detail="project name already exists",
        ) from None
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    repos = store.repos.list_for_project(project_id)
    return ProjectRead(
        id=project.id,
        name=project.name,
        description=project.description,
        kind=project.kind,
        created_at=project.created_at,
        updated_at=project.updated_at,
        repo_count=len(repos),
    )


@router.delete("/projects/{project_id}")
def delete_project(
    project_id: str,
    store: Store = Depends(_get_store),
) -> dict:
    if is_local_mode():
        raise HTTPException(
            status_code=403,
            detail="Local mode runs as a single-project workspace",
        )
    ok = store.projects.delete(project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="project not found")
    return {"ok": True}


@router.post("/projects/{project_id}/repos/{repo_id}", status_code=201)
def attach_repo(
    project_id: str,
    repo_id: str,
    store: Store = Depends(_get_store),
) -> dict:
    ok = store.repos.attach(project_id, repo_id)
    if not ok:
        raise HTTPException(
            status_code=404,
            detail="project or repo not found",
        )
    rescan_summary: dict = {}
    try:
        from evariste.services.scanning import rescan_project
        result = rescan_project(project_id=project_id, store=store)
        rescan_summary = {
            "snapshot_version": result.snapshot_version,
            "nodes": result.nodes,
            "repos": [
                {
                    "name": row.repo_name,
                    "status": row.status,
                    "nodes": row.nodes_added,
                    "message": row.message,
                }
                for row in result.per_repo
            ],
        }
    except Exception as exc:
        rescan_summary = {"error": str(exc)[:200]}
    return {
        "ok": True,
        "project_id": project_id,
        "repo_id": repo_id,
        "rescan": rescan_summary,
    }


@router.delete("/projects/{project_id}/repos/{repo_id}")
def detach_repo(
    project_id: str,  # noqa: ARG001
    repo_id: str,
    store: Store = Depends(_get_store),
) -> dict:
    ok = store.repos.detach(repo_id)
    if not ok:
        raise HTTPException(status_code=404, detail="repo not found")
    return {"ok": True}


@router.post("/projects/{project_id}/rescan", response_model=RescanResponse)
def rescan_project_endpoint(
    project_id: str,
    store: Store = Depends(_get_store),
) -> RescanResponse:
    """Scan every attached repo and store a fresh workspace snapshot."""
    project = store.projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")

    from evariste.services.scanning import rescan_project

    result = rescan_project(project_id=project_id, store=store)
    return RescanResponse(
        snapshot_version=result.snapshot_version,
        nodes=result.nodes,
        edges=result.edges,
        per_repo=[
            RescanRepoRow(
                repo_id=r.repo_id,
                repo_name=r.repo_name,
                provider=r.provider,
                status=r.status,  # type: ignore[arg-type]
                message=r.message,
                nodes_added=r.nodes_added,
            )
            for r in result.per_repo
        ],
    )
