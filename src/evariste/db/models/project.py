"""Projects, the repos grouped under them, and VCS integrations."""
from __future__ import annotations

from typing import Optional

from sqlalchemy import ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from evariste.db.base import Base, created_at, prefixed_id, timestamp


class Project(Base):
    """A user-facing group of repos; its graph is the union of their scans."""

    __tablename__ = "projects"
    __table_args__ = (UniqueConstraint("tenant_id", "name"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("prj"))
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[Optional[str]] = mapped_column(String(4000))
    # ``"example"`` for the built-in self-scan; ``None`` for the user's own.
    kind: Mapped[Optional[str]] = mapped_column(String(16))
    # Permanent public Live URL: ``/p/{preview_hash}/``. Unlisted capability
    # token — minted once, never rotated (so shared links stay valid).
    preview_hash: Mapped[Optional[str]] = mapped_column(String(32), unique=True, index=True)
    created_at: Mapped[int] = created_at()
    updated_at: Mapped[Optional[int]] = timestamp()


class Repo(Base):
    """A repository a tenant scans; optionally attached to one project."""

    __tablename__ = "repos"

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("repo"))
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("projects.id", ondelete="SET NULL"), index=True)
    owner_user_id: Mapped[Optional[str]] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(200))
    provider: Mapped[Optional[str]] = mapped_column(String(32))
    provider_repo_id: Mapped[Optional[str]] = mapped_column(String(200))
    default_branch: Mapped[str] = mapped_column(String(100), default="main")
    created_at: Mapped[int] = created_at()
    last_scanned_at: Mapped[Optional[int]] = timestamp()
    last_scan_version: Mapped[Optional[str]] = mapped_column(String(64))


class Integration(Base):
    """One OAuth connection (GitHub) per tenant and provider."""

    __tablename__ = "integrations"
    __table_args__ = (UniqueConstraint("tenant_id", "provider"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("ig"))
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    provider: Mapped[str] = mapped_column(String(32))
    user_login: Mapped[Optional[str]] = mapped_column(String(200))
    scopes: Mapped[Optional[str]] = mapped_column(String(1000))
    access_token: Mapped[str] = mapped_column(Text)
    refresh_token: Mapped[Optional[str]] = mapped_column(Text)
    connected_at: Mapped[int] = created_at()
    expires_at: Mapped[Optional[int]] = timestamp()
