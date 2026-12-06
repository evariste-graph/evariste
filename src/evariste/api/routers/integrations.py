"""Local integrations and configured OpenRouter model discovery."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from evariste.api.deps import _get_store
from evariste.repositories import Store
from evariste.schemas.project import IntegrationRead

router = APIRouter(prefix="/user", tags=["user — workspace"])


class HostedModel(BaseModel):
    """One model configured on the server via OpenRouter."""

    id: str
    label: str
    input_usd: float
    output_usd: float
    reasoning: bool = False


@router.get("/integrations", response_model=List[IntegrationRead])
def list_integrations(
    store: Store = Depends(_get_store),
) -> List[IntegrationRead]:
    rows = store.integrations.list()
    return [IntegrationRead.model_validate(r, from_attributes=True) for r in rows]


@router.get("/hosted-models", response_model=List[HostedModel])
def hosted_models() -> List[HostedModel]:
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
