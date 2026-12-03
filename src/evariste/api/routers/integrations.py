"""Local integrations endpoint."""

from __future__ import annotations

from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends

from evariste.api.deps import _get_store, _user_dep
from evariste.auth.tenancy import Tenant
from evariste.repositories import Store
from evariste.schemas.project import IntegrationRead

router = APIRouter(prefix="/user", tags=["user — workspace"])


@router.get("/integrations", response_model=List[IntegrationRead])
def list_integrations(
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> List[IntegrationRead]:
    tenant, _ = auth
    rows = store.integrations.list(tenant.id)
    return [IntegrationRead.model_validate(r, from_attributes=True) for r in rows]
