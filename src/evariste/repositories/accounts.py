"""Tenants, API keys, users and the audit log."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select

from evariste.core.api_keys import hash_key, issue_key
from evariste.db.base import now
from evariste.db.models import ApiKey, AuditLog, Tenant, User
from evariste.repositories.base import Repository


class TenantRepository(Repository):

    def create(self, *, plan: str = "free", sub_status: str = "trialing",
               key_label: Optional[str] = "default", live_key: bool = True,
               email: Optional[str] = None,
               display_name: Optional[str] = None) -> Tuple[Tenant, str]:
        """New tenant plus its first API key, in one transaction. Returns the raw key once."""
        raw_key = issue_key(live=live_key)
        tenant = Tenant(sub_status=sub_status, plan=plan, email=email, display_name=display_name)
        with self.db.session() as s:
            s.add(tenant)
            s.flush()
            s.add(ApiKey(key_hash=hash_key(raw_key), tenant_id=tenant.id, label=key_label))
        return tenant, raw_key

    def create_bare(self, *, plan: str = "free", sub_status: str = "trialing",
                    email: Optional[str] = None,
                    display_name: Optional[str] = None) -> Tenant:
        """New tenant without an API key; keys are minted from the workspace."""
        tenant = Tenant(sub_status=sub_status, plan=plan, email=email, display_name=display_name)
        with self.db.session() as s:
            s.add(tenant)
        return tenant

    def get(self, tenant_id: str) -> Optional[Tenant]:
        with self.db.session() as s:
            return s.get(Tenant, tenant_id)

    def list(self) -> List[Tenant]:
        with self.db.session() as s:
            return list(s.scalars(select(Tenant)))

    def update(self, tenant_id: str, **fields: Any) -> bool:
        """Set the given columns; ``None`` values are skipped."""
        patch = {k: v for k, v in fields.items() if v is not None}
        if not patch:
            return False
        with self.db.session() as s:
            tenant = s.get(Tenant, tenant_id)
            if tenant is None:
                return False
            for key, value in patch.items():
                setattr(tenant, key, value)
            return True

    def set_plan(self, tenant_id: str, plan: str) -> bool:
        return self.update(tenant_id, plan=plan)

    def set_status(self, tenant_id: str, status: str) -> bool:
        return self.update(tenant_id, sub_status=status)

    def set_contact(self, tenant_id: str, *, email: Optional[str] = None,
                    display_name: Optional[str] = None) -> bool:
        return self.update(tenant_id, email=email, display_name=display_name)


class ApiKeyRepository(Repository):

    def find_tenant(self, key_hash: str) -> Optional[Tenant]:
        """Bearer resolver hot path. Revoked and unknown keys both return ``None``."""
        with self.db.session() as s:
            key = s.get(ApiKey, key_hash)
            if key is None or key.revoked_at is not None:
                return None
            return s.get(Tenant, key.tenant_id)

    def touch(self, key_hash: str) -> None:
        with self.db.session() as s:
            key = s.get(ApiKey, key_hash)
            if key is not None:
                key.last_used_at = now()

    def list(self, tenant_id: str) -> List[ApiKey]:
        with self.db.session() as s:
            return list(s.scalars(select(ApiKey).where(ApiKey.tenant_id == tenant_id)
                                  .order_by(ApiKey.created_at.desc())))

    def mint(self, tenant_id: str, label: Optional[str] = None) -> str:
        """Issue a key for an existing tenant; ``ValueError`` if it does not exist."""
        raw = issue_key(live=True)
        with self.db.session() as s:
            if s.get(Tenant, tenant_id) is None:
                raise ValueError("unknown tenant")
            s.add(ApiKey(key_hash=hash_key(raw), tenant_id=tenant_id, label=label or "issued"))
        return raw

    def revoke(self, key_hash: str, *, tenant_id: Optional[str] = None) -> bool:
        """Revoke once. With ``tenant_id`` the key must belong to that tenant."""
        with self.db.session() as s:
            key = s.get(ApiKey, key_hash)
            if key is None or key.revoked_at is not None:
                return False
            if tenant_id is not None and key.tenant_id != tenant_id:
                return False
            key.revoked_at = now()
            return True

    def revoke_raw(self, tenant_id: str, raw_key: str) -> bool:
        return self.revoke(hash_key(raw_key), tenant_id=tenant_id)

    def revoke_fingerprint(self, tenant_id: str, fingerprint: str) -> bool:
        """Revoke the tenant's one active key whose hash starts with ``fingerprint``."""
        if len(fingerprint) < 12:
            return False
        with self.db.session() as s:
            hashes = list(s.scalars(select(ApiKey.key_hash).where(
                ApiKey.tenant_id == tenant_id, ApiKey.revoked_at.is_(None),
                ApiKey.key_hash.startswith(fingerprint, autoescape=True))))
        return len(hashes) == 1 and self.revoke(hashes[0], tenant_id=tenant_id)


class UserRepository(Repository):
    """Emails are stored lowercased so the unique index is case-insensitive."""

    def create(self, *, tenant_id: str, email: str, password_hash: Optional[str],
               display_name: Optional[str] = None, role: str = "owner") -> User:
        user = User(tenant_id=tenant_id, email=email.strip().lower(),
                    password_hash=password_hash, display_name=display_name, role=role)
        with self.db.session() as s:
            s.add(user)
        return user

    def get(self, user_id: str) -> Optional[User]:
        with self.db.session() as s:
            return s.get(User, user_id)

    def find_by_email(self, email: str) -> Optional[User]:
        with self.db.session() as s:
            return s.scalar(select(User).where(User.email == email.strip().lower()))

    def list(self, tenant_id: str) -> List[User]:
        with self.db.session() as s:
            return list(s.scalars(select(User).where(User.tenant_id == tenant_id)
                                  .order_by(User.created_at.asc())))

    def update_profile(self, user_id: str, **changes: Optional[str]) -> Optional[User]:
        """Set each of ``first_name``, ``last_name``, ``handle`` passed."""
        unknown = set(changes) - {"first_name", "last_name", "handle"}
        if unknown:
            raise TypeError(f"cannot update {sorted(unknown)}")
        with self.db.session() as s:
            user = s.get(User, user_id)
            if user is None:
                return None
            for field, value in changes.items():
                setattr(user, field, value)
            full = " ".join(p for p in (user.first_name, user.last_name) if p)
            if full:
                user.display_name = full
            return user

    def touch_login(self, user_id: str) -> None:
        with self.db.session() as s:
            user = s.get(User, user_id)
            if user is not None:
                user.last_login_at = now()


class AuditRepository(Repository):

    def record(self, *, tenant_id: str, event: str, user_id: Optional[str] = None,
               ip_hash: Optional[str] = None,
               metadata: Optional[Dict[str, Any]] = None) -> AuditLog:
        entry = AuditLog(tenant_id=tenant_id, user_id=user_id, event=event, ip_hash=ip_hash,
                         metadata_json=json.dumps(metadata) if metadata else None)
        with self.db.session() as s:
            s.add(entry)
        return entry

    def list(self, tenant_id: str, *, limit: int = 50,
             before_id: Optional[int] = None) -> List[AuditLog]:
        """Newest first; ``before_id`` is the cursor for the next page."""
        stmt = (select(AuditLog).where(AuditLog.tenant_id == tenant_id)
                .order_by(AuditLog.id.desc()).limit(min(max(1, limit), 200)))
        if before_id is not None:
            stmt = stmt.where(AuditLog.id < before_id)
        with self.db.session() as s:
            return list(s.scalars(stmt))
