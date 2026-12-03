"""Accounts: tenants, their API keys, users and audit log."""
from __future__ import annotations

from typing import Optional

from sqlalchemy import BigInteger, ForeignKey, Index, Integer, String, Text, text
from sqlalchemy.orm import Mapped, mapped_column

from evariste.db.base import Base, created_at, now, prefixed_id, timestamp


class Tenant(Base):
    """Workspace container and auth root. Every other row is scoped by ``tenant_id``."""

    __tablename__ = "tenants"

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("tnt"))
    sub_status: Mapped[str] = mapped_column(String(32), default="trialing")
    plan: Mapped[str] = mapped_column(String(32), default="free")
    email: Mapped[Optional[str]] = mapped_column(String(320))
    display_name: Mapped[Optional[str]] = mapped_column(String(200))
    seats: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    example_seeded_at: Mapped[Optional[int]] = timestamp()
    created_at: Mapped[int] = created_at()

    def is_active(self) -> bool:
        from evariste.core.owners import is_owner
        return self.sub_status in ("active", "trialing", "past_due") or is_owner(self.email)


class ApiKey(Base):
    """``sha256(raw_key)`` is the primary key; the raw key is shown once at mint."""

    __tablename__ = "api_keys"

    key_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    label: Mapped[Optional[str]] = mapped_column(String(64))
    created_at: Mapped[int] = created_at()
    last_used_at: Mapped[Optional[int]] = timestamp()
    revoked_at: Mapped[Optional[int]] = timestamp()


class User(Base):
    """A person in a workspace tenant."""

    __tablename__ = "users"
    __table_args__ = (
        Index("uq_users_handle", "handle", unique=True,
              sqlite_where=text("handle IS NOT NULL"),
              postgresql_where=text("handle IS NOT NULL")),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("usr"))
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    password_hash: Mapped[Optional[str]] = mapped_column(Text)
    display_name: Mapped[Optional[str]] = mapped_column(String(200))
    first_name: Mapped[Optional[str]] = mapped_column(String(100))
    last_name: Mapped[Optional[str]] = mapped_column(String(100))
    handle: Mapped[Optional[str]] = mapped_column(String(32))
    role: Mapped[str] = mapped_column(String(32), default="owner")
    created_at: Mapped[int] = created_at()
    last_login_at: Mapped[Optional[int]] = timestamp()


class AuditLog(Base):
    """Append-only tenant event ledger behind ``GET /user/logs``."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer(), "sqlite"),
                                    primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(32), index=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(32))
    event: Mapped[str] = mapped_column(String(100))
    ip_hash: Mapped[Optional[str]] = mapped_column(String(64))
    metadata_json: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[int] = mapped_column(BigInteger, default=now, index=True)
