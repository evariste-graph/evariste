"""Shared helpers for the ``/user`` routers."""

from __future__ import annotations

import hashlib
import os
from typing import Optional

from fastapi import Request

from evariste.auth.tenancy import issue_jwt
from evariste.schemas.account import UserRead
from evariste.schemas.api import ProfileResponse, SessionResponse


def _registration_enabled() -> bool:
    return os.getenv("EVARISTE_PUBLIC_SIGNUP") == "1"


def _mask(s: Optional[str], keep: int = 6) -> Optional[str]:
    if not s:
        return None
    if len(s) <= keep + 3:
        return s[:3] + "…"
    return s[:keep] + "…"


def _hash_ip(request: Request) -> Optional[str]:
    xff = request.headers.get("x-forwarded-for")
    ip = (xff.split(",")[0] if xff else "").strip() or (
        request.client.host if request.client else ""
    )
    if not ip:
        return None
    return hashlib.sha256(ip.encode("utf-8")).hexdigest()[:16]


def _mint_session(user, ttl_seconds: int = 60 * 60 * 24 * 7) -> SessionResponse:
    tok = issue_jwt(
        user_id=user.id, tenant_id=user.tenant_id,
        extra_claims={"role": user.role, "email": user.email},
        ttl_seconds=ttl_seconds,
    )
    return SessionResponse(
        access_token=tok, expires_in=ttl_seconds,
        user=UserRead.model_validate(user, from_attributes=True),
    )


def _profile_response(rec) -> ProfileResponse:
    return ProfileResponse(
        tenant_id=rec.id,
        plan=rec.plan,
        sub_status=rec.sub_status,
        email=rec.email,
        display_name=rec.display_name,
        created_at=rec.created_at,
    )
