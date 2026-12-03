"""``/user/projects/{id}/databases``: named databases, the SQL console, and
the approvals the chat asks for on guarded ones."""
from __future__ import annotations

from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException

from evariste.api.deps import _get_store, _user_dep
from evariste.db.models import Tenant
from evariste.repositories import Store
from evariste.schemas.workspace import (
    DatabaseCatalogsView, DatabaseFromCatalog, DatabaseImportBody, DatabasesDiscoverView,
    DatabasesView, DatabaseUpsert, DatabaseView, DbApprovalDecision, DbApprovalView, SqlResult, SqlRun,
)
from evariste.services import databases as dbs

router = APIRouter(prefix="/user", tags=["user"])


def _project(store: Store, tenant_id: str, user_id: Optional[str], project_id: str, need: str) -> None:
    from evariste.services.teams import require_project_access
    if store.projects.get(tenant_id, project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    require_project_access(store, tenant_id, user_id, project_id, need)


def _view(store: Store, tenant_id: str, project_id: str) -> DatabasesView:
    # Secrets connection strings ↔ named DBs must stay one mapping.
    try:
        dbs.sync_secret_mapping(store, tenant_id, project_id)
    except Exception:
        pass
    return DatabasesView(
        databases=[DatabaseView(**dbs.describe(d, store, tenant_id, project_id))
                   for d in store.databases.list(tenant_id, project_id)],
        services=[r.name for r in store.repos.list_for_project(tenant_id, project_id)],
        approvals=[DbApprovalView(**dbs.approval_view(store, tenant_id, project_id, a))
                   for a in store.db_approvals.list(tenant_id, project_id)],
    )


@router.get("/projects/{project_id}/databases", response_model=DatabasesView)
def list_databases(
    project_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> DatabasesView:
    """The project's databases (no passwords), its services, and recent approvals."""
    tenant, user_id = auth
    _project(store, tenant.id, user_id, project_id, "read")
    return _view(store, tenant.id, project_id)


@router.get("/projects/{project_id}/databases/discover", response_model=DatabasesDiscoverView)
def discover_databases(
    project_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> DatabasesDiscoverView:
    """Connection strings already in Secrets — import these instead of pasting from scratch."""
    tenant, user_id = auth
    _project(store, tenant.id, user_id, project_id, "read")
    return DatabasesDiscoverView(items=dbs.discover_from_secrets(store, tenant.id, project_id))


@router.post("/projects/{project_id}/databases/import", response_model=DatabasesView)
def import_databases(
    project_id: str,
    body: DatabaseImportBody,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> DatabasesView:
    """Seal selected Secrets connection strings as named databases the chat can use."""
    tenant, user_id = auth
    _project(store, tenant.id, user_id, project_id, "write")
    try:
        for item in body.items:
            dbs.import_from_secret(
                store, tenant.id, project_id, var=item.var, name=item.name,
                kind=item.kind, notes=item.notes,
            )
    except dbs.DatabaseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _restart_live(store, tenant.id, project_id)
    return _view(store, tenant.id, project_id)


@router.get("/projects/{project_id}/databases/{database_id}/catalogs",
            response_model=DatabaseCatalogsView)
def list_database_catalogs(
    project_id: str,
    database_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> DatabaseCatalogsView:
    """List other databases on the same SQL host (e.g. every TENANT* catalog)."""
    tenant, user_id = auth
    _project(store, tenant.id, user_id, project_id, "read")
    if store.databases.get(tenant.id, project_id, database_id) is None:
        raise HTTPException(status_code=404, detail="database not found")
    try:
        raw = dbs.list_catalogs(store, tenant.id, project_id, database_id)
    except dbs.DatabaseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DatabaseCatalogsView(**raw)


@router.post("/projects/{project_id}/databases/{database_id}/catalogs",
             response_model=DatabaseView)
def import_database_catalog(
    project_id: str,
    database_id: str,
    body: DatabaseFromCatalog,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> DatabaseView:
    """Add another catalog on the same host, reusing this connection's credentials."""
    tenant, user_id = auth
    _project(store, tenant.id, user_id, project_id, "write")
    if store.databases.get(tenant.id, project_id, database_id) is None:
        raise HTTPException(status_code=404, detail="database not found")
    try:
        row = dbs.import_catalog(
            store, tenant.id, project_id, database_id,
            catalog=body.catalog, name=body.name, kind=body.kind, notes=body.notes,
            bindings=[b.model_dump() for b in body.bindings],
        )
    except dbs.DatabaseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _restart_live(store, tenant.id, project_id)
    return DatabaseView(**dbs.describe(row))


def _save(store: Store, tenant_id: str, project_id: str, body: DatabaseUpsert,
          database_id: Optional[str]) -> DatabaseView:
    try:
        row = dbs.save(store, tenant_id, project_id, name=body.name, url=body.url, engine=body.engine,
                       kind=body.kind, policy=body.policy,
                       bindings=[b.model_dump() for b in body.bindings], notes=body.notes,
                       database_id=database_id)
    except dbs.DatabaseError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return DatabaseView(**dbs.describe(row))


@router.post("/projects/{project_id}/databases", response_model=DatabaseView)
def create_database(
    project_id: str,
    body: DatabaseUpsert,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> DatabaseView:
    """Seal a connection string under a name the chat and Live use."""
    tenant, user_id = auth
    _project(store, tenant.id, user_id, project_id, "write")
    view = _save(store, tenant.id, project_id, body, None)
    _restart_live(store, tenant.id, project_id)
    return view


@router.put("/projects/{project_id}/databases/{database_id}", response_model=DatabaseView)
def update_database(
    project_id: str,
    database_id: str,
    body: DatabaseUpsert,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> DatabaseView:
    """Change a database; without ``url`` the sealed connection stays."""
    tenant, user_id = auth
    _project(store, tenant.id, user_id, project_id, "write")
    if store.databases.get(tenant.id, project_id, database_id) is None:
        raise HTTPException(status_code=404, detail="database not found")
    view = _save(store, tenant.id, project_id, body, database_id)
    _restart_live(store, tenant.id, project_id)
    return view


@router.delete("/projects/{project_id}/databases/{database_id}")
def delete_database(
    project_id: str,
    database_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> dict:
    tenant, user_id = auth
    _project(store, tenant.id, user_id, project_id, "write")
    if not store.databases.delete(tenant.id, project_id, database_id):
        raise HTTPException(status_code=404, detail="database not found")
    _restart_live(store, tenant.id, project_id)
    return {"ok": True}


@router.post("/projects/{project_id}/databases/{database_id}/sql", response_model=SqlResult)
def run_database_sql(
    project_id: str,
    database_id: str,
    body: SqlRun,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> SqlResult:
    """The console: reads always run (rolled back); a write on a guarded
    database needs ``confirm``, and a read-only one refuses it."""
    tenant, user_id = auth
    db = store.databases.get(tenant.id, project_id, database_id)
    if db is None:
        raise HTTPException(status_code=404, detail="database not found")
    reading = dbs.is_read(body.sql, db["engine"])
    _project(store, tenant.id, user_id, project_id, "read" if reading else "write")
    if not reading and db["policy"] == "approve" and not body.confirm:
        raise HTTPException(status_code=409, detail=(
            f"{db['name']} is a {db['kind']} database and this SQL changes it. Confirm to run it."))
    try:
        out = dbs.run_sql(
            store, tenant.id, project_id, database_id, body.sql,
            write=not reading, requested_by=user_id,
            person_confirmed=body.confirm,
        )
    except dbs.DatabaseError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return SqlResult(**out) if out.get("status") != "approval_required" else SqlResult(
        database=out["database"], status="approval_required", approval_id=out["approval_id"],
        message=out["message"])


@router.get("/projects/{project_id}/db-approvals", response_model=List[DbApprovalView])
def list_db_approvals(
    project_id: str,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> List[DbApprovalView]:
    tenant, user_id = auth
    _project(store, tenant.id, user_id, project_id, "read")
    return [DbApprovalView(**dbs.approval_view(store, tenant.id, project_id, a))
            for a in store.db_approvals.list(tenant.id, project_id)]


@router.post("/projects/{project_id}/db-approvals/{approval_id}", response_model=DbApprovalView)
def decide_db_approval(
    project_id: str,
    approval_id: str,
    body: DbApprovalDecision,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> DbApprovalView:
    """Approve (run exactly what was asked) or reject a guarded write."""
    tenant, user_id = auth
    _project(store, tenant.id, user_id, project_id, "write")
    if store.db_approvals.get(tenant.id, project_id, approval_id) is None:
        raise HTTPException(status_code=404, detail="approval not found")
    try:
        view = dbs.decide(
            store, tenant.id, project_id, approval_id,
            approve=body.approve, user_id=user_id,
        )
    except dbs.DatabaseError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return DbApprovalView(**view)


def _restart_live(store: Store, tenant_id: str, project_id: str) -> None:
    """Bindings changed: a running Live picks the databases up on restart."""
    from evariste.services.preview import current
    if current(tenant_id, project_id) is None:
        return
    try:
        from evariste.services.repo_workspace import ensure_workspace
        from evariste.services.views import paths, run_live
        session = ensure_workspace(tenant_id=tenant_id, project_id=project_id, store=store)
        if session is None:
            return
        from evariste.services.project_graph import graph_with_memory
        graph = graph_with_memory(store, tenant_id, project_id)[0]
        run_live(session, store, tenant_id, project_id, graph,
                 [n for n, _ in paths(session, "live")])
    except Exception:
        import logging
        logging.getLogger(__name__).warning("Live restart after a database change failed", exc_info=True)
