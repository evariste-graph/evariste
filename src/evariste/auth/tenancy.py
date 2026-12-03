"""Tenant model, API-key issuance, and the Bearer-token resolver."""

from __future__ import annotations

import base64
import functools
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import time
from typing import Any, Dict, Optional, Protocol, Tuple

from evariste.core.api_keys import (
    KEY_BODY_HEX_LEN,
    KEY_PREFIX_LIVE,
    KEY_PREFIX_TEST,
    hash_key,
)
from evariste.db.models import Tenant

TENANT_ID_PREFIX = "tnt_"
TENANT_ID_HEX_LEN = 16


class TenantError(Exception):
    """Base class for tenancy resolution errors."""


class TenantNotFound(TenantError):
    """The presented Bearer token did not match any active key or session."""


class TenantSuspended(TenantError):
    """Key resolved, but the tenant is inactive."""


def issue_tenant_id() -> str:
    return TENANT_ID_PREFIX + secrets.token_hex(TENANT_ID_HEX_LEN // 2)


def parse_bearer(header_value: Optional[str]) -> Optional[str]:
    if not header_value:
        return None
    parts = header_value.strip().split(maxsplit=1)
    if len(parts) != 2:
        return None
    scheme, token = parts
    if scheme.lower() != "bearer":
        return None
    token = token.strip()
    if not token:
        return None
    return token


def looks_like_evariste_key(token: str) -> bool:
    if not (token.startswith(KEY_PREFIX_LIVE) or token.startswith(KEY_PREFIX_TEST)):
        return False
    body = token.split("_", 2)[-1]
    if len(body) != KEY_BODY_HEX_LEN:
        return False
    try:
        int(body, 16)
    except ValueError:
        return False
    return True


LOCAL_BEARER_TOKEN = "evariste-local"
LOCAL_EMAIL = "local@evariste.local"


def local_mode_enabled() -> bool:
    """True when ``EVARISTE_LOCAL_MODE`` enables single-project local mode."""
    return os.environ.get("EVARISTE_LOCAL_MODE", "").strip().lower() in ("1", "true", "yes")


def _discover_local_repos(root: Path) -> list[Tuple[str, Path]]:
    """Return ``[(repo_name, path), ...]`` for a local workspace directory on disk."""
    seen_paths: set[str] = set()
    results: list[Tuple[str, Path]] = []

    def _add(name: str, p: Path) -> None:
        resolved = p.resolve()
        key = str(resolved)
        if key not in seen_paths and resolved.is_dir():
            seen_paths.add(key)
            results.append((name or resolved.name or "workspace", resolved))

    skip = {".git", ".cursor", ".evariste", ".venv", "venv", "node_modules", "__pycache__", "dist", "build"}
    child_git_repos: list[Tuple[str, Path]] = []
    try:
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if child.name.startswith(".") or child.name in skip or not child.is_dir():
                continue
            if (child / ".git").exists():
                child_git_repos.append((child.name, child.resolve()))
    except OSError:
        pass
    if child_git_repos:
        for name, p in child_git_repos:
            _add(name, p)
    else:
        _add(root.name or "workspace", root)

    manifest = root / ".evariste" / "repos.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for item in (data.get("repos") or []) if isinstance(data, dict) else []:
                if isinstance(item, dict) and item.get("path"):
                    p = Path(str(item["path"])).expanduser()
                    _add(str(item.get("name") or p.name), p)
                elif isinstance(item, str):
                    p = Path(item).expanduser()
                    _add(p.name, p)
        except Exception:
            pass
    return results


def ensure_local_project(store: Any, tenant_id: str) -> str:
    """Ensure the local workspace tenant has its single project and attach local disk repos."""
    projects = getattr(store, "projects", None)
    if projects is None:
        return ""
    existing = [p for p in projects.list(tenant_id) if p.get("kind") != "example"]
    if existing:
        project_id = str(existing[0]["id"])
    else:
        name = os.environ.get("EVARISTE_PROJECT_NAME", "Workspace").strip() or "Workspace"
        created = projects.create(
            tenant_id=tenant_id,
            name=name,
            description="Local single-project workspace",
        )
        project_id = str(created.id)

    raw_local_path = os.environ.get("EVARISTE_LOCAL_REPO_PATH", "").strip()
    repos_repo = getattr(store, "repos", None)
    if raw_local_path and repos_repo is not None:
        local_root = Path(raw_local_path).expanduser()
        if local_root.is_dir():
            discovered = _discover_local_repos(local_root.resolve())
            current_repos = {r.name: r for r in repos_repo.list(tenant_id)}
            attached_ids = {r.id for r in repos_repo.list_for_project(tenant_id, project_id)}
            for repo_name, repo_path in discovered:
                row = current_repos.get(repo_name)
                if row is None:
                    row = repos_repo.create(
                        tenant_id=tenant_id,
                        name=repo_name,
                        provider="local",
                        provider_repo_id=str(repo_path),
                    )
                if row.id not in attached_ids:
                    repos_repo.attach(tenant_id, project_id, row.id)

    return project_id


def ensure_local_identity(store: Any) -> Tuple[Tenant, str]:
    """Idempotently provision and return the local ``(Tenant, user_id)``."""
    user = store.users.find_by_email(LOCAL_EMAIL)
    if user is not None:
        tenant = _tenant_by_id(store, user.tenant_id)
        if tenant is not None:
            ensure_local_project(store, tenant.id)
            return tenant, user.id

    try:
        tx = getattr(store, "transaction", None)
        if callable(tx):
            with tx():
                tenant_row = store.tenants.create_bare(
                    plan="team",
                    sub_status="active",
                    email=LOCAL_EMAIL,
                    display_name="Local Workspace",
                )
                user = store.users.create(
                    tenant_id=tenant_row.id,
                    email=LOCAL_EMAIL,
                    password_hash=None,
                    display_name="Local Workspace",
                    role="owner",
                )
        else:
            tenant_row = store.tenants.create_bare(
                plan="team",
                sub_status="active",
                email=LOCAL_EMAIL,
                display_name="Local Workspace",
            )
            user = store.users.create(
                tenant_id=tenant_row.id,
                email=LOCAL_EMAIL,
                password_hash=None,
                display_name="Local Workspace",
                role="owner",
            )
        tenant = _tenant_by_id(store, tenant_row.id)
        if tenant is None:
            raise TenantNotFound("failed to load local tenant")
        ensure_local_project(store, tenant.id)
        return tenant, user.id
    except Exception:
        user = store.users.find_by_email(LOCAL_EMAIL)
        if user is not None:
            tenant = _tenant_by_id(store, user.tenant_id)
            if tenant is not None:
                return tenant, user.id
        raise


def resolve_bearer(
    presented_token: Optional[str],
    *,
    store: "TenantStore",
) -> Tenant:
    if local_mode_enabled() and presented_token in (None, "", LOCAL_BEARER_TOKEN):
        return ensure_local_identity(store)[0]
    if presented_token is None:
        raise TenantNotFound("missing Bearer token")
    if not looks_like_evariste_key(presented_token):
        raise TenantNotFound("malformed key")
    digest = hash_key(presented_token)
    tenant = store.api_keys.find_tenant(digest)
    if tenant is None:
        raise TenantNotFound("unknown key")
    if not tenant.is_active():
        raise TenantSuspended(f"tenant {tenant.id} sub_status={tenant.sub_status}")
    try:
        store.api_keys.touch(digest)
    except Exception:
        pass
    return tenant


def constant_time_eq(a: str, b: str) -> bool:
    return hmac.compare_digest(a, b)


class _ApiKeyLookup(Protocol):
    def find_tenant(self, key_hash: str) -> Optional[Tenant]: ...
    def touch(self, key_hash: str) -> None: ...


class _TenantLookup(Protocol):
    def get(self, tenant_id: str) -> Optional[Tenant]: ...


class _UserLookup(Protocol):
    def find_by_email(self, email: str) -> Any: ...


class TenantStore(Protocol):
    api_keys: _ApiKeyLookup
    tenants: _TenantLookup
    users: _UserLookup


_PBKDF2_ITERS = 600_000
_PBKDF2_DKLEN = 32
_PBKDF2_SALT_BYTES = 16


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(data: str) -> bytes:
    pad = (-len(data)) % 4
    return base64.urlsafe_b64decode(data + "=" * pad)


def hash_password(password: str) -> str:
    if not isinstance(password, str) or not password:
        raise ValueError("password must be a non-empty str")
    salt = secrets.token_bytes(_PBKDF2_SALT_BYTES)
    dk = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERS, _PBKDF2_DKLEN,
    )
    return f"pbkdf2$sha256${_PBKDF2_ITERS}${_b64u(salt)}${_b64u(dk)}"


def verify_password(password: str, stored: Optional[str]) -> bool:
    if not stored or not isinstance(stored, str):
        return False
    parts = stored.split("$")
    if len(parts) != 5 or parts[0] != "pbkdf2" or parts[1] != "sha256":
        return False
    try:
        iters = int(parts[2])
        salt = _b64u_decode(parts[3])
        expected = _b64u_decode(parts[4])
    except (ValueError, TypeError):
        return False
    dk = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, iters, len(expected),
    )
    return hmac.compare_digest(dk, expected)


_JWT_ALG = "HS256"
_JWT_HEADER = _b64u(json.dumps(
    {"alg": _JWT_ALG, "typ": "JWT"}, separators=(",", ":"),
).encode("ascii"))
_JWT_DEFAULT_TTL = 60 * 60 * 24 * 7


class JWTError(Exception):
    """Raised by :func:`verify_jwt` on any validation failure."""


@functools.lru_cache(maxsize=1)
def _dev_jwt_secret() -> bytes:
    return secrets.token_bytes(32)


def _jwt_secret() -> bytes:
    raw = os.getenv("EVARISTE_JWT_SECRET")
    if raw:
        return raw.encode("utf-8")
    return _dev_jwt_secret()


def issue_jwt(
    *,
    user_id: str,
    tenant_id: str,
    extra_claims: Optional[Dict[str, Any]] = None,
    ttl_seconds: int = _JWT_DEFAULT_TTL,
) -> str:
    now = int(time.time())
    payload: Dict[str, Any] = dict(extra_claims or {})
    payload.update({
        "sub": user_id,
        "tid": tenant_id,
        "iat": now,
        "exp": now + max(60, int(ttl_seconds)),
        "jti": secrets.token_hex(8),
    })
    body = _b64u(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{_JWT_HEADER}.{body}".encode("ascii")
    sig = hmac.new(_jwt_secret(), signing_input, hashlib.sha256).digest()
    return f"{_JWT_HEADER}.{body}.{_b64u(sig)}"


def verify_jwt(token: str) -> Dict[str, Any]:
    if not isinstance(token, str):
        raise JWTError("not a string")
    parts = token.split(".")
    if len(parts) != 3:
        raise JWTError("malformed")
    header_b64, body_b64, sig_b64 = parts
    try:
        header = json.loads(_b64u_decode(header_b64))
    except (ValueError, TypeError):
        raise JWTError("bad header")
    if header.get("alg") != _JWT_ALG or header.get("typ") not in ("JWT", None):
        raise JWTError("bad alg")
    signing_input = f"{header_b64}.{body_b64}".encode("ascii")
    expected = hmac.new(_jwt_secret(), signing_input, hashlib.sha256).digest()
    try:
        presented = _b64u_decode(sig_b64)
    except (ValueError, TypeError):
        raise JWTError("bad sig")
    if not hmac.compare_digest(expected, presented):
        raise JWTError("sig mismatch")
    try:
        claims = json.loads(_b64u_decode(body_b64))
    except (ValueError, TypeError):
        raise JWTError("bad payload")
    if not isinstance(claims, dict):
        raise JWTError("bad payload")
    exp = claims.get("exp")
    if not isinstance(exp, int) or exp <= int(time.time()):
        raise JWTError("expired")
    return claims


def resolve_bearer_any(
    presented_token: Optional[str],
    *,
    store: "TenantStore",
) -> Tuple[Tenant, Optional[str]]:
    if local_mode_enabled() and presented_token in (None, "", LOCAL_BEARER_TOKEN):
        return ensure_local_identity(store)
    if presented_token is None:
        raise TenantNotFound("missing Bearer token")

    if looks_like_evariste_key(presented_token):
        return resolve_bearer(presented_token, store=store), None

    if presented_token.count(".") == 2:
        try:
            claims = verify_jwt(presented_token)
        except JWTError as e:
            raise TenantNotFound(f"jwt: {e}") from None
        tenant_id = claims.get("tid")
        user_id = claims.get("sub")
        if not isinstance(tenant_id, str) or not isinstance(user_id, str):
            raise TenantNotFound("jwt: missing claims")
        tenant = _tenant_by_id(store, tenant_id)
        if tenant is None:
            raise TenantNotFound("tenant gone")
        if not tenant.is_active():
            raise TenantSuspended(f"tenant {tenant.id} sub_status={tenant.sub_status}")
        return tenant, user_id

    raise TenantNotFound("unknown token shape")


def _tenant_by_id(store: "TenantStore", tenant_id: str) -> Optional[Tenant]:
    return store.tenants.get(tenant_id)
