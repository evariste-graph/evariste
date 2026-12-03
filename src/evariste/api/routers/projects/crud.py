"""``/user/projects`` CRUD, repo attach/detach, developments, savings log, rescan."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
)
from sqlalchemy.exc import IntegrityError

from evariste.api.deps import _get_store, _user_dep
from evariste.auth.tenancy import (
    Tenant,
)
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
from evariste.services.savings_history import savings_history

log = logging.getLogger(__name__)

# Module-level router — see sibling modules for the rationale.
router = APIRouter(prefix="/user", tags=["user"])




@router.get("/projects", response_model=List[ProjectListItem])
def list_projects(
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> List[ProjectListItem]:
    tenant, user_id = auth
    from evariste.auth.tenancy import ensure_local_project, local_mode_enabled
    from evariste.services.teams import visible_project_ids

    savings = store.savings.totals_by_project(tenant.id)
    if local_mode_enabled():
        only_id = ensure_local_project(store, tenant.id)
        return [
            ProjectListItem(**row, savings=ProjectSavings(**savings.get(row["id"], {})))
            for row in store.projects.list(tenant.id)
            if row["id"] == only_id
        ]

    visible = visible_project_ids(store, tenant.id, user_id)
    if visible is None:
        # A fresh account would otherwise land on an empty dashboard.
        # The example row is this product's own graph; the scan itself
        # waits until that project's graph route is opened.
        from evariste.services.example_project import ensure_example_project
        ensure_example_project(store, tenant.id)
    return [
        ProjectListItem(**row, savings=ProjectSavings(**savings.get(row["id"], {})))
        for row in store.projects.list(tenant.id)
        if visible is None or row["id"] in visible
    ]


@router.get("/developments", response_model=List[Development])
def list_developments(
    limit: int = 8,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> List[Development]:
    """Newest code changes across the account's projects, scan by scan.
    Scans that changed no endpoint or symbol are skipped."""
    from evariste.graph.diff import cached_diff, is_empty
    from evariste.services.teams import visible_project_ids

    tenant, user_id = auth
    visible = visible_project_ids(store, tenant.id, user_id)
    out: List[Development] = []
    for row in store.projects.list(tenant.id):
        if visible is not None and row["id"] not in visible:
            continue
        snaps = store.snapshots.for_stream(tenant.id, project_stream(row["id"]), limit=6)
        for new, old in zip(snaps, snaps[1:]):
            diff = cached_diff(store, tenant.id, old.version, new.version)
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
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> SavingsHistory:
    """Daily graph savings next to what the same turns would have cost
    opening files, plus the memories and snapshots the graph keeps."""
    tenant, _ = auth
    return savings_history(store, tenant.id, days=days, project_id=project_id)


@router.get("/projects/{project_id}/savings/log", response_model=List[SavingsLogRow])
def project_savings_log(
    project_id: str,
    limit: int = 50,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> List[SavingsLogRow]:
    """Per-turn ledger of what the graph saved."""
    tenant, _ = auth
    if store.projects.get(tenant.id, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    rows = store.savings.list(tenant.id, project_id, limit=max(1, min(limit, 200)))
    return [SavingsLogRow(**{k: v for k, v in r.to_dict().items()
                             if k in SavingsLogRow.model_fields}) for r in rows]


@router.post("/projects", response_model=ProjectRead, status_code=201)
def create_project(
    body: ProjectCreate,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProjectRead:
    tenant, _user_id = auth
    from evariste.auth.tenancy import local_mode_enabled
    from evariste.services.teams import require_owner

    if local_mode_enabled():
        existing = [p for p in store.projects.list(tenant.id) if p.get("kind") != "example"]
        if existing:
            raise HTTPException(
                status_code=403,
                detail="Local mode runs a single project workspace. Attach repositories inside your workspace instead of creating multiple projects.",
            )
    require_owner(store, tenant.id, _user_id)
    try:
        project = store.projects.create(
            tenant_id=tenant.id,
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
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProjectDetail:
    tenant, _ = auth
    project = store.projects.get(tenant.id, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    repos = store.repos.list_for_project(tenant.id, project_id)
    totals = store.savings.totals(tenant.id, project_id)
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
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProjectRead:
    tenant, user_id = auth
    from evariste.services.teams import require_owner
    require_owner(store, tenant.id, user_id)
    patch_data = body.model_dump(exclude_unset=True)
    if not patch_data:
        raise HTTPException(
            status_code=400,
            detail="provide name and/or description",
        )
    try:
        project = store.projects.update(
            tenant.id, project_id, **patch_data,
        )
    except IntegrityError:
        raise HTTPException(
            status_code=409, detail="project name already exists",
        ) from None
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    repos = store.repos.list_for_project(tenant.id, project_id)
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
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> dict:
    tenant, user_id = auth
    from evariste.auth.tenancy import local_mode_enabled
    from evariste.services.teams import require_owner

    if local_mode_enabled():
        raise HTTPException(
            status_code=403,
            detail="Cannot delete the workspace project in single-project local mode.",
        )
    require_owner(store, tenant.id, user_id)
    ok = store.projects.delete(tenant.id, project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="project not found")
    store.audit.record(
        tenant_id=tenant.id, user_id=user_id,
        event="project.delete",
        metadata={"project_id": project_id},
    )
    return {"ok": True}


@router.post("/projects/{project_id}/repos/{repo_id}", status_code=201)
def attach_repo(
    project_id: str,
    repo_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> dict:
    tenant, user_id = auth
    from evariste.services.teams import require_owner
    require_owner(store, tenant.id, user_id)
    ok = store.repos.attach(tenant.id, project_id, repo_id)
    if not ok:
        raise HTTPException(
            status_code=404,
            detail="project or repo not found",
        )
    store.audit.record(
        tenant_id=tenant.id, user_id=user_id,
        event="project.attach_repo",
        metadata={"project_id": project_id, "repo_id": repo_id},
    )
    # The graph should include the repo as soon as it is attached.
    # A missing token or a clone error stays on the rescan row;
    # the attach itself already succeeded.
    rescan_summary: dict = {}
    try:
        from evariste.services.scanning import rescan_project
        result = rescan_project(
            tenant_id=tenant.id, project_id=project_id, store=store,
        )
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
    project_id: str,  # noqa: ARG001  (kept so URL mirrors attach)
    repo_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> dict:
    tenant, user_id = auth
    from evariste.services.teams import require_owner
    require_owner(store, tenant.id, user_id)
    ok = store.repos.detach(tenant.id, repo_id)
    if not ok:
        raise HTTPException(status_code=404, detail="repo not found")
    store.audit.record(
        tenant_id=tenant.id, user_id=user_id,
        event="project.detach_repo",
        metadata={"repo_id": repo_id},
    )
    return {"ok": True}


@router.post("/projects/{project_id}/rescan", response_model=RescanResponse)
def rescan_project_endpoint(
    project_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> RescanResponse:
    """Clone every attached repo server-side, scan, and store a
    fresh tenant snapshot.

    Plain ``def`` so FastAPI runs both the DB lookup and ``git clone`` +
    ``static.scan`` on its worker threadpool without stalling the event loop.
    """
    tenant, _ = auth
    project = store.projects.get(tenant.id, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")

    # Lazy import so ``evariste audit`` + the typecheck pass don't
    # pay the ``static`` import cost unless the dashboard-rescan
    # path is actually hit.
    from evariste.services.scanning import rescan_project

    result = rescan_project(
        tenant_id=tenant.id,
        project_id=project_id,
        store=store,
    )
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
