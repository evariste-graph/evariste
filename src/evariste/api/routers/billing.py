"""Local workspace status and configured OpenRouter model discovery."""

from __future__ import annotations

from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException

from evariste.api.deps import _get_store, _user_dep
from evariste.auth.tenancy import Tenant
from evariste.repositories import Store, month_start
from evariste.schemas.api import BillingStatusResponse, HostedModel

router = APIRouter(prefix="/user", tags=["user"])


@router.get("/billing/status", response_model=BillingStatusResponse)
def billing_status(
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> BillingStatusResponse:
    tenant, _user_id = auth
    rec = store.tenants.get(tenant.id)
    if rec is None:
        raise HTTPException(status_code=404, detail="tenant missing")
    from evariste.core.owners import is_owner
    from evariste.services.pricing import hosted_key

    owner = is_owner(rec.email)
    return BillingStatusResponse(
        seats=100,
        included_usd=0.0,
        previews=10,
        people=100,
        projects=10000,
        repos=10000,
        included_left_usd=0.0,
        plan=rec.plan,
        sub_status=rec.sub_status,
        next_action="Open Workspace to inspect the graph or configure LLM keys.",
        hosted_models=bool(hosted_key("openrouter")),
        owner=owner,
        token_markup=0.0 if owner else 1.0,
        usage_month=store.llm_usage.since(tenant.id, month_start(), source="hosted"),
    )


@router.get("/billing/hosted-models", response_model=List[HostedModel])
def hosted_models(
    _auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
) -> List[HostedModel]:
    from evariste.services import openrouter

    if openrouter.key() is None:
        return []
    return [
        HostedModel(
            id=m["id"],
            label=m["label"],
            reasoning=bool(m.get("reasoning")),
            input_usd=round(float(m["input_usd"]), 4),
            output_usd=round(float(m["output_usd"]), 4),
        )
        for m in openrouter.models()
    ]
