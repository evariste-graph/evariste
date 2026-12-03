"""Project members, joined or invited."""
from __future__ import annotations

from typing import List, Optional

from sqlalchemy import select

from evariste.db.base import now
from evariste.db.models import ProjectMember, User
from evariste.repositories.base import Repository


class ProjectMemberRepository(Repository):
    """Who may work on which project of the account, and what they may do."""

    def put(self, tenant_id: str, project_id: str, email: str, *, role: str,
            can_push_main: bool, branches: str, user_id: Optional[str] = None) -> ProjectMember:
        """Add ``email`` to the project, or change what they may do there."""
        email = email.strip().lower()
        with self.db.session() as s:
            row = s.scalar(select(ProjectMember).where(
                ProjectMember.project_id == project_id, ProjectMember.email == email))
            if row is None:
                row = ProjectMember(tenant_id=tenant_id, project_id=project_id, email=email)
                s.add(row)
            row.role, row.can_push_main, row.branches = role, can_push_main, branches
            if user_id and row.user_id is None:
                row.user_id, row.joined_at = user_id, now()
            return row

    def get(self, tenant_id: str, member_id: str) -> Optional[ProjectMember]:
        with self.db.session() as s:
            row = s.get(ProjectMember, member_id)
            return row if row is not None and row.tenant_id == tenant_id else None

    def remove(self, tenant_id: str, member_id: str) -> bool:
        with self.db.session() as s:
            row = s.get(ProjectMember, member_id)
            if row is None or row.tenant_id != tenant_id:
                return False
            s.delete(row)
            return True

    def remove_person(self, tenant_id: str, email: str) -> int:
        """Take ``email`` off every project of the account."""
        with self.db.session() as s:
            rows = list(s.scalars(select(ProjectMember).where(
                ProjectMember.tenant_id == tenant_id, ProjectMember.email == email.strip().lower())))
            for row in rows:
                s.delete(row)
            return len(rows)

    def for_project(self, tenant_id: str, project_id: str) -> List[ProjectMember]:
        with self.db.session() as s:
            return list(s.scalars(select(ProjectMember).where(
                ProjectMember.tenant_id == tenant_id, ProjectMember.project_id == project_id)
                .order_by(ProjectMember.invited_at)))

    def for_tenant(self, tenant_id: str) -> List[ProjectMember]:
        with self.db.session() as s:
            return list(s.scalars(select(ProjectMember).where(
                ProjectMember.tenant_id == tenant_id).order_by(ProjectMember.email)))

    def for_user(self, tenant_id: str, user_id: str) -> List[ProjectMember]:
        with self.db.session() as s:
            return list(s.scalars(select(ProjectMember).where(
                ProjectMember.tenant_id == tenant_id, ProjectMember.user_id == user_id)))

    def pending_invite(self, email: str) -> Optional[ProjectMember]:
        """The oldest invite for ``email`` that nobody has claimed yet."""
        with self.db.session() as s:
            return s.scalar(select(ProjectMember).where(
                ProjectMember.email == email.strip().lower(), ProjectMember.user_id.is_(None))
                .order_by(ProjectMember.invited_at).limit(1))

    def claim(self, user: User) -> int:
        """Join ``user`` to every project their email was invited to in their account."""
        with self.db.session() as s:
            rows = list(s.scalars(select(ProjectMember).where(
                ProjectMember.email == user.email, ProjectMember.tenant_id == user.tenant_id,
                ProjectMember.user_id.is_(None))))
            for row in rows:
                row.user_id, row.joined_at = user.id, now()
            return len(rows)

