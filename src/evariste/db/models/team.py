"""Who may work on a project: one person per project (``ProjectMember``).

The account (tenant) is the team account; its owners decide which projects
each person reaches and what they may do there. ``Team`` / ``TeamMember`` /
``ProjectGrant`` are the earlier group model, copied into ``ProjectMember``
by migration 0006 and no longer read.
"""
from __future__ import annotations

from typing import Optional

from sqlalchemy import Boolean, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from evariste.db.base import Base, created_at, prefixed_id, timestamp


class Team(Base):
    """A named group of the tenant's users. Owners manage it."""

    __tablename__ = "teams"
    __table_args__ = (UniqueConstraint("tenant_id", "name"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("team"))
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    created_at: Mapped[int] = created_at()


class TeamMember(Base):
    """One person on a team, by email. ``user_id`` is set once they have an
    account in this tenant; until then the row is a pending invite."""

    __tablename__ = "team_members"
    __table_args__ = (UniqueConstraint("team_id", "email"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("tmm"))
    team_id: Mapped[str] = mapped_column(ForeignKey("teams.id", ondelete="CASCADE"), index=True)
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    email: Mapped[str] = mapped_column(String(320), index=True)
    user_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True)
    invited_at: Mapped[int] = created_at()
    joined_at: Mapped[Optional[int]] = timestamp()


class ProjectGrant(Base):
    """What one team may do on one project.

    ``role``: ``read`` (graph, ask and plan turns) or ``write`` (edit turns,
    push its branches). ``can_push_main`` lets it push onto the default
    branch. ``branches`` is a comma list of glob patterns the team may work
    on (``evariste/*,feature/*``); ``*`` is any branch.
    """

    __tablename__ = "project_grants"
    __table_args__ = (UniqueConstraint("project_id", "team_id"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("grant"))
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[str] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    team_id: Mapped[str] = mapped_column(ForeignKey("teams.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(16), default="write")
    can_push_main: Mapped[bool] = mapped_column(Boolean, default=False)
    branches: Mapped[str] = mapped_column(String(1000), default="*")
    created_at: Mapped[int] = created_at()


class ProjectMember(Base):
    """One person on one project, by email, and what they may do there.

    ``role``: ``read`` (graph, ask and plan turns) or ``write`` (edit turns,
    push its branches). ``can_push_main`` lets them push onto the default
    branch. ``branches``: comma list of glob patterns (``evariste/*``); ``*``
    is any. ``user_id`` is set once they have an account in this tenant;
    until then the row is a pending invite."""

    __tablename__ = "project_members"
    __table_args__ = (UniqueConstraint("project_id", "email"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: prefixed_id("pmb"))
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[str] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    email: Mapped[str] = mapped_column(String(320), index=True)
    user_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True)
    role: Mapped[str] = mapped_column(String(16), default="write")
    can_push_main: Mapped[bool] = mapped_column(Boolean, default=False)
    branches: Mapped[str] = mapped_column(String(1000), default="*")
    invited_at: Mapped[int] = created_at()
    joined_at: Mapped[Optional[int]] = timestamp()
