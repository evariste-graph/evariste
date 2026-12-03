"""Authentication and tenancy for the local workspace gateway."""

from evariste.auth.deps import authenticate_key, authenticate_user, make_bearer_dep
from evariste.auth.tenancy import (
    JWTError,
    Tenant,
    TenantError,
    TenantNotFound,
    TenantSuspended,
    hash_password,
    issue_jwt,
    looks_like_evariste_key,
    parse_bearer,
    resolve_bearer,
    resolve_bearer_any,
    verify_jwt,
    verify_password,
)

__all__ = [
    "JWTError",
    "Tenant",
    "TenantError",
    "TenantNotFound",
    "TenantSuspended",
    "hash_password",
    "issue_jwt",
    "looks_like_evariste_key",
    "parse_bearer",
    "resolve_bearer",
    "resolve_bearer_any",
    "verify_jwt",
    "verify_password",
    "make_bearer_dep",
    "authenticate_key",
    "authenticate_user",
]
