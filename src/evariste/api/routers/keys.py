"""API-key management + install-hint helper.

Every route takes ``_user_dep``: a session JWT from the dashboard or an
``sk_live_...`` key from the CLI, so the Keys page and machine callers
reach the same install hint (hosted ``/v1/mcp`` URL + Cursor config).
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request

from evariste.auth.tenancy import Tenant
from evariste.schemas.account import ApiKeyRead
from evariste.repositories import Store
from evariste.api.deps import _get_store, _user_dep
from evariste.api.mcp_mount import MCP_HTTP_PATH, MCP_WS_PATH
from evariste.schemas.api import (
    ApiKeyMeta,
    InstallHintResponse,
    MintKeyRequest,
    MintKeyResponse,
    RevokeKeyRequest,
)
from evariste.api.utils import _hash_ip

# Module-level router with full ``/user`` prefix — see the sibling
# modules for the rationale (Évariste scanner prefix propagation).
router = APIRouter(prefix="/user", tags=["user"])


@router.get("/keys", response_model=List[ApiKeyMeta])
def list_keys(
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> List[ApiKeyMeta]:
    # Dashboard-called endpoint, so we use ``_user_dep`` which
    # accepts both ``sk_live_...`` keys (CLI, MCP) and Auth
    # session JWTs (the React dashboard). We don't need the
    # ``user_id`` here — "list my tenant's keys" is a tenant
    # scope, not a per-human scope — so we unpack-and-ignore.
    tenant, _user_id = auth
    # Store returns raw ``ApiKey`` ORM rows; we project them to
    # ``ApiKeyRead`` (which trims the full SHA-256 to a 12-char
    # fingerprint) and then flatten into the wire DTO. The
    # two-step is deliberate: ``ApiKeyRead.from_row`` is the
    # canonical "safe to leak" projection used elsewhere, so the
    # endpoint stays a one-liner adapter.
    projected = [ApiKeyRead.from_row(r) for r in store.api_keys.list(tenant.id)]
    return [
        ApiKeyMeta(
            fingerprint=p.fingerprint,
            label=p.label,
            created_at=p.created_at,
            last_used_at=p.last_used_at,
            revoked_at=p.revoked_at,
        )
        for p in projected
    ]


@router.post("/keys", response_model=MintKeyResponse)
def mint_key(
    body: MintKeyRequest,
    request: Request,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> MintKeyResponse:
    tenant, user_id = auth
    try:
        raw = store.api_keys.mint(tenant.id, label=body.label)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    store.audit.record(
        tenant_id=tenant.id, user_id=user_id, event="apikey.mint",
        ip_hash=_hash_ip(request),
        metadata={"label": body.label},
    )
    return MintKeyResponse(api_key=raw)


@router.post("/keys/revoke")
def revoke_key(
    body: RevokeKeyRequest,
    request: Request,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
    store: Store = Depends(_get_store),
) -> dict:
    tenant, user_id = auth
    ok = (store.api_keys.revoke_fingerprint(tenant.id, body.fingerprint) if body.fingerprint
          else store.api_keys.revoke_raw(tenant.id, (body.api_key or "").strip()))
    if not ok:
        raise HTTPException(
            status_code=404,
            detail="key not found, already revoked, or not yours",
        )
    store.audit.record(
        tenant_id=tenant.id, user_id=user_id, event="apikey.revoke",
        ip_hash=_hash_ip(request),
    )
    return {"ok": True}


@router.get("/install-hint", response_model=InstallHintResponse)
def install_hint(
    request: Request,
    auth: Tuple[Tenant, Optional[str]] = Depends(_user_dep),
) -> InstallHintResponse:
    host = request.headers.get("host", "localhost")
    scheme = "https" if request.headers.get("x-forwarded-proto") == "https" else (
        "https" if not host.startswith("127.") and host != "localhost" else "http"
    )
    if os.getenv("EVARISTE_PUBLIC_HTTPS") == "1":
        scheme = "https"
    gateway = f"{scheme}://{host}".rstrip("/")
    curl = (
        f'curl -fsSL {gateway}/install.sh | sh -s -- '
        f'--key <YOUR_API_KEY>'
    )
    ws_scheme = "wss" if scheme == "https" else "ws"
    ws_url = f"{ws_scheme}://{host}{MCP_WS_PATH}"
    mcp_url = f"{gateway}{MCP_HTTP_PATH}"
    return InstallHintResponse(
        curl_install=curl,
        websocket_url=ws_url,
        mcp_url=mcp_url,
        cursor_config={"mcpServers": {"evariste": {
            "url": mcp_url,
            "headers": {"Authorization": "Bearer <YOUR_API_KEY>"},
        }}},
        note="Replace <YOUR_API_KEY> with a key from POST /user/keys or register.",
    )
