"""Repo CRUD + audit-log paging.

Both surfaces use ``_user_dep`` because write-side audit events
need the acting ``user_id`` and the log reader is a logged-in
operation anyway.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request

from evariste.auth.tenancy import Tenant
from evariste.schemas.account import AuditLogRead
from evariste.schemas.project import RepoCreate, RepoRead
from evariste.repositories import Store
from evariste.api.deps import _get_store, _user_dep
from evariste.schemas.api import AuditPage
from evariste.api.utils import _hash_ip

# Module-level router — see sibling modules for the rationale.
router = APIRouter(prefix="/user", tags=["user"])


@router.get("/repos", response_model=List[RepoRead])
def list_repos(
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> List[RepoRead]:
    tenant, _ = auth
    # SQLModel row → RepoRead by attribute: FastAPI does this
    # itself because ``response_model=List[RepoRead]``. No hand
    # mapper needed.
    return store.repos.list(tenant.id)         # type: ignore[return-value]


@router.post("/repos", response_model=RepoRead, status_code=201)
def create_repo(
    body: RepoCreate,
    request: Request,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> RepoRead:
    """Register a repo under the current tenant.

    Request body is the :class:`RepoCreate` SQLModel; the inserted
    row comes back as :class:`Repo` and FastAPI serialises it
    through :class:`RepoRead` which drops the internal
    ``tenant_id`` / ``owner_user_id`` columns.
    """
    tenant, user_id = auth
    repo = store.repos.create(
        tenant_id=tenant.id, owner_user_id=user_id, name=body.name,
        provider=body.provider,
        provider_repo_id=body.provider_repo_id,
        default_branch=body.default_branch,
    )
    store.audit.record(
        tenant_id=tenant.id, user_id=user_id, event="repo.create",
        ip_hash=_hash_ip(request),
        metadata={"repo_id": repo.id, "name": repo.name,
                  "provider": repo.provider},
    )
    return repo                                 # type: ignore[return-value]


@router.delete("/repos/{repo_id}")
def delete_repo(
    repo_id: str,
    request: Request,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> dict:
    tenant, user_id = auth
    ok = store.repos.delete(tenant.id, repo_id)
    if not ok:
        raise HTTPException(status_code=404, detail="repo not found")
    store.audit.record(
        tenant_id=tenant.id, user_id=user_id, event="repo.delete",
        ip_hash=_hash_ip(request),
        metadata={"repo_id": repo_id},
    )
    return {"ok": True}


# --------------------------------------------------------------- #
# Audit log — "all sort of logs"                                  #
# --------------------------------------------------------------- #
@router.get("/logs", response_model=AuditPage)
def read_logs(
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
    limit: int = 50,
    before_id: Optional[int] = None,
) -> AuditPage:
    """Page the tenant's audit log in reverse chronological order.

    :class:`AuditLogRead.from_row` is the single place where
    ``metadata_json`` (storage) is parsed back into ``metadata``
    (dict, API shape). The frontend doesn't have to touch JSON
    twice.
    """
    tenant, _ = auth
    rows = store.audit.list(tenant.id, limit=limit, before_id=before_id)
    entries = [AuditLogRead.from_row(r) for r in rows]
    next_cursor = entries[-1].id if len(entries) == limit else None
    return AuditPage(entries=entries, next_cursor=next_cursor)
