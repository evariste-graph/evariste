"""Pydantic request/response DTOs for the ``/user`` BFF.

These shapes are the WIRE contract — the frontend (hand-typed in
``evariste-frontend/src/api/client.ts``, or auto-generated via
``openapi-ts``) binds against them exactly. Changes here are
API changes.

The module has zero FastAPI / Store dependencies — it's just pydantic —
so it can be imported by anything (tests, OpenAPI exporters, migration
tooling) without side effects.

Row-backed read/write models (``UserRead``, ``UserCreate``,
``RepoRead``, ``AuditLogRead``, …) live next to their domain in
:mod:`.account` and :mod:`.project`; they are built from the SQLAlchemy
rows in :mod:`evariste.db.models` via ``from_attributes``. Only the
response envelopes that aren't tied to a single row stay here.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from evariste.schemas.account import AuditLogRead, UserRead


# --------------------------------------------------------------------------- #
# Registration / session                                                      #
# --------------------------------------------------------------------------- #


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    display_name: Optional[str] = Field(None, max_length=200)
    plan: str = Field(default="free", max_length=64)


class RegisterResponse(BaseModel):
    tenant_id: str
    api_key: str = Field(description="Shown once — store in evariste login.")
    plan: str
    sub_status: str
    email: str


class SessionResponse(BaseModel):
    """JWT + user metadata the frontend caches in ``localStorage``.

    The JWT itself carries ``tid`` + ``sub`` claims; we also return
    them inline so the dashboard can render "Signed in as alice@x.com"
    without a round-trip to ``/user/me``.
    """

    access_token: str = Field(description="HS256 JWT; put in Bearer header.")
    token_type: str = "bearer"
    expires_in: int
    user: UserRead


# --------------------------------------------------------------------------- #
# Profile                                                                     #
# --------------------------------------------------------------------------- #


class ProfileResponse(BaseModel):
    tenant_id: str
    plan: str
    sub_status: str
    email: Optional[str]
    display_name: Optional[str]
    created_at: int


class PatchProfileRequest(BaseModel):
    email: Optional[str] = Field(None, max_length=320)
    display_name: Optional[str] = Field(None, max_length=200)


# --------------------------------------------------------------------------- #
# API keys                                                                    #
# --------------------------------------------------------------------------- #


class ApiKeyMeta(BaseModel):
    fingerprint: str
    label: Optional[str]
    created_at: int
    last_used_at: Optional[int]
    revoked_at: Optional[int]


class MintKeyRequest(BaseModel):
    label: Optional[str] = Field(None, max_length=64)


class MintKeyResponse(BaseModel):
    api_key: str = Field(description="Full key; shown once.")


class RevokeKeyRequest(BaseModel):
    """Either the secret itself or the fingerprint the key list shows."""

    api_key: Optional[str] = Field(default=None, description="The sk_live_… secret to revoke.")
    fingerprint: Optional[str] = Field(default=None, min_length=12, max_length=64,
                                       pattern=r"^[0-9a-f]+$")

    @model_validator(mode="after")
    def _one_of(self) -> "RevokeKeyRequest":
        if bool(self.api_key) == bool(self.fingerprint):
            raise ValueError("send api_key or fingerprint")
        return self


class InstallHintResponse(BaseModel):
    curl_install: str
    websocket_url: str
    mcp_url: str = Field(description="Streamable HTTP MCP; what Cursor's remote config points at.")
    cursor_config: Dict[str, Any] = Field(description="Paste into .cursor/mcp.json with a real key.")
    note: str


# --------------------------------------------------------------------------- #
# Workspace & Model Status                                                    #
# --------------------------------------------------------------------------- #


class HostedModel(BaseModel):
    """One model configured on the server via OpenRouter."""

    id: str
    label: str
    input_usd: float
    output_usd: float
    reasoning: bool = False


class BillingStatusResponse(BaseModel):
    plan: str
    sub_status: str
    next_action: str
    hosted_models: bool = False
    owner: bool = False
    token_markup: float = 1.0
    usage_month: Dict[str, float] = Field(default_factory=dict)
    seats: int = 1
    included_usd: float = 0.0
    previews: int = 1
    people: int = 1
    projects: int = 1
    repos: int = 3
    included_left_usd: float = 0.0


# --------------------------------------------------------------------------- #
# Audit log                                                                   #
# --------------------------------------------------------------------------- #


class AuditPage(BaseModel):
    """Paged response wrapper for ``GET /user/logs``."""

    entries: List[AuditLogRead]
    next_cursor: Optional[int] = Field(
        None,
        description="Pass as ?before_id= to fetch the previous page.",
    )
