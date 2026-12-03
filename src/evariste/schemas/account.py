"""API shapes for tenants, keys, users and the audit log.

``*Read`` models are what endpoints return; they read ORM rows directly
(``from_attributes``) and carry no secrets. ``*Create`` / ``*Login`` are
request bodies with only the fields a client may set.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ReadModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class TenantRead(ReadModel):
    id: str
    sub_status: str
    plan: str
    email: Optional[str] = None
    display_name: Optional[str] = None
    created_at: int


class ApiKeyRead(ReadModel):
    """Only a 12-char fingerprint of the hash is ever shown."""

    fingerprint: str
    label: Optional[str]
    created_at: int
    last_used_at: Optional[int]
    revoked_at: Optional[int]

    @classmethod
    def from_row(cls, row: Any) -> "ApiKeyRead":
        return cls(fingerprint=row.key_hash[:12], label=row.label, created_at=row.created_at,
                   last_used_at=row.last_used_at, revoked_at=row.revoked_at)


class UserRead(ReadModel):
    id: str
    tenant_id: str
    email: str
    display_name: Optional[str] = None
    role: str = "owner"
    created_at: int
    last_login_at: Optional[int]


HANDLE_PATTERN = r"^[a-z0-9][a-z0-9_-]{1,30}[a-z0-9]$"


class ProfileRead(BaseModel):
    """``GET /user/account/profile``: the signed-in person and their plan."""

    email: str
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    handle: Optional[str] = None
    member_since: int
    plan: str
    sub_status: str


class ProfilePatch(BaseModel):
    """Fields left out are unchanged; a blank one clears it. Handles are
    3–32 lowercase letters, digits, ``-`` or ``_``, unique across Évariste."""

    first_name: Optional[str] = Field(default=None, max_length=100)
    last_name: Optional[str] = Field(default=None, max_length=100)
    handle: Optional[str] = Field(default=None, max_length=32)

    @field_validator("first_name", "last_name", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        return value.strip() or None if isinstance(value, str) else value

    @field_validator("handle", mode="before")
    @classmethod
    def _handle(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        value = value.strip().lstrip("@").lower()
        if not value:
            return None
        if not re.fullmatch(HANDLE_PATTERN, value):
            raise ValueError("3 to 32 characters: lowercase letters, digits, - or _")
        return value


class UserCreate(BaseModel):
    """``POST /user/signup``. No ``role``: a client cannot sign up as admin."""

    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=8, max_length=256)
    display_name: Optional[str] = Field(default=None, max_length=200)


class UserLogin(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=1, max_length=256)


class AuditLogRead(ReadModel):
    id: int
    event: str
    user_id: Optional[str]
    ip_hash: Optional[str]
    metadata: Optional[dict] = None
    created_at: int

    @classmethod
    def from_row(cls, row: Any) -> "AuditLogRead":
        meta: Optional[dict] = None
        if row.metadata_json:
            try:
                meta = json.loads(row.metadata_json)
            except json.JSONDecodeError:
                meta = {"raw": row.metadata_json}
        return cls(id=row.id or 0, event=row.event, user_id=row.user_id,
                   ip_hash=row.ip_hash, metadata=meta, created_at=row.created_at)
