"""``/user/account``: profile, usage across every payer, spending."""

from __future__ import annotations

from typing import Optional, Tuple

from fastapi import APIRouter, Depends, Query

from evariste.api.deps import _get_store, _user_dep
from evariste.auth.tenancy import Tenant
from evariste.repositories import Store
from evariste.schemas.account import ProfilePatch, ProfileRead
from evariste.schemas.usage import SpendingReport, UsageReport
from evariste.services.account import (
    get_profile, spending_report, update_profile, usage_report,
)

router = APIRouter(prefix="/user", tags=["user"])


@router.get("/account/profile", response_model=ProfileRead)
def get_account_profile(
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProfileRead:
    tenant, user_id = auth
    return get_profile(store, tenant.id, user_id)


@router.patch("/account/profile", response_model=ProfileRead)
def patch_account_profile(
    body: ProfilePatch,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> ProfileRead:
    tenant, user_id = auth
    return update_profile(store, tenant.id, user_id, body)


@router.get("/account/usage", response_model=UsageReport)
def get_account_usage(
    days: int = Query(default=30, ge=1, le=365),
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> UsageReport:
    """Tokens of every chat turn (hosted, own key, Cursor) and what it edited."""
    tenant, _ = auth
    return usage_report(store, tenant.id, days=days)


@router.get("/account/spending", response_model=SpendingReport)
def get_account_spending(
    months: int = Query(default=6, ge=1, le=24),
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> SpendingReport:
    tenant, _ = auth
    return spending_report(store, tenant.id, months=months)
