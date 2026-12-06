"""Projects, the repos grouped under them, and VCS integrations."""
from __future__ import annotations

from typing import Optional

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from evariste.db.base import Base, created_at, prefixed_id, timestamp


class Project(Base):
    """A workspace group of repos; its graph is the union of their scans."""

    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("prj"))
    name: Mapped[str] = mapped_column(String(120), unique=True)
    description: Mapped[Optional[str]] = mapped_column(String(4000))
    kind: Mapped[Optional[str]] = mapped_column(String(16))
    preview_hash: Mapped[Optional[str]] = mapped_column(String(32), unique=True, index=True)
    created_at: Mapped[int] = created_at()
    updated_at: Mapped[Optional[int]] = timestamp()


class Repo(Base):
    """A repository scanned in the workspace; optionally attached to one project."""

    __tablename__ = "repos"

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("repo"))
    project_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("projects.id", ondelete="SET NULL"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    provider: Mapped[Optional[str]] = mapped_column(String(32))
    provider_repo_id: Mapped[Optional[str]] = mapped_column(String(200))
    default_branch: Mapped[str] = mapped_column(String(100), default="main")
    created_at: Mapped[int] = created_at()
    last_scanned_at: Mapped[Optional[int]] = timestamp()
    last_scan_version: Mapped[Optional[str]] = mapped_column(String(64))


class Integration(Base):
    """One VCS connection per provider."""

    __tablename__ = "integrations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("ig"))
    provider: Mapped[str] = mapped_column(String(32), unique=True)
    user_login: Mapped[Optional[str]] = mapped_column(String(200))
    scopes: Mapped[Optional[str]] = mapped_column(String(1000))
    access_token: Mapped[str] = mapped_column(Text)
    refresh_token: Mapped[Optional[str]] = mapped_column(Text)
    connected_at: Mapped[int] = created_at()
    expires_at: Mapped[Optional[int]] = timestamp()
