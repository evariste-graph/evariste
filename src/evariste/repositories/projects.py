"""Projects, repos and OAuth integrations. Every call is tenant-scoped:
a cross-tenant id behaves like a missing one so the API answers 404."""
from __future__ import annotations

import secrets
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select, update

from evariste.db.base import now
from evariste.db.models import Integration, Project, Repo
from evariste.repositories.base import Repository


def _mint_preview_hash() -> str:
    """URL-safe id for ``/p/{hash}/`` — short enough to share, long enough to guess poorly."""
    return secrets.token_urlsafe(16)[:22]


class ProjectRepository(Repository):

    def create(self, *, tenant_id: str, name: str,
               description: Optional[str] = None, kind: Optional[str] = None) -> Project:
        """``IntegrityError`` if the tenant already has a project with this name."""
        project = Project(
            tenant_id=tenant_id, name=name, description=description, kind=kind,
            preview_hash=_mint_preview_hash(),
        )
        with self.db.session() as s:
            s.add(project)
        return project

    def list(self, tenant_id: str) -> List[Dict[str, Any]]:
        """Each project with its ``repo_count``, in one query."""
        repo_count = (select(func.count(Repo.id)).where(Repo.project_id == Project.id)
                      .correlate(Project).scalar_subquery())
        stmt = (select(Project.id, Project.name, Project.description, Project.kind,
                       Project.created_at,
                       Project.updated_at, repo_count.label("repo_count"))
                .where(Project.tenant_id == tenant_id).order_by(Project.name.asc()))
        with self.db.session() as s:
            return [dict(row._mapping) for row in s.execute(stmt)]

    def get(self, tenant_id: str, project_id: str) -> Optional[Project]:
        with self.db.session() as s:
            project = s.get(Project, project_id)
            return project if project is not None and project.tenant_id == tenant_id else None

    def get_by_preview_hash(self, preview_hash: str) -> Optional[Project]:
        """Public Live lookup: the hash alone identifies the project."""
        if not preview_hash:
            return None
        with self.db.session() as s:
            return s.scalar(select(Project).where(Project.preview_hash == preview_hash))

    def ensure_preview_hash(self, tenant_id: str, project_id: str) -> Optional[str]:
        """Stable ``/p/{hash}/`` id — mint once, never rotate."""
        with self.db.session() as s:
            project = s.get(Project, project_id)
            if project is None or project.tenant_id != tenant_id:
                return None
            if project.preview_hash:
                return project.preview_hash
            for _ in range(5):
                candidate = _mint_preview_hash()
                taken = s.scalar(select(Project.id).where(Project.preview_hash == candidate))
                if taken is None:
                    project.preview_hash = candidate
                    project.updated_at = now()
                    return candidate
            return None

    def update(self, tenant_id: str, project_id: str, **changes: Optional[str]) -> Optional[Project]:
        """Sets each field passed; ``description=None`` clears it."""
        unknown = set(changes) - {"name", "description"}
        if unknown:
            raise TypeError(f"cannot update {sorted(unknown)}")
        with self.db.session() as s:
            project = s.get(Project, project_id)
            if project is None or project.tenant_id != tenant_id:
                return None
            for field, value in changes.items():
                setattr(project, field, value)
            project.updated_at = now()
            return project

    def delete(self, tenant_id: str, project_id: str) -> bool:
        """Repos in the project are kept and detached."""
        with self.db.session() as s:
            project = s.get(Project, project_id)
            if project is None or project.tenant_id != tenant_id:
                return False
            s.execute(update(Repo).where(Repo.project_id == project_id).values(project_id=None))
            s.delete(project)
            return True


class RepoRepository(Repository):

    def create(self, *, tenant_id: str, name: str, owner_user_id: Optional[str] = None,
               provider: Optional[str] = None, provider_repo_id: Optional[str] = None,
               default_branch: str = "main") -> Repo:
        repo = Repo(tenant_id=tenant_id, owner_user_id=owner_user_id, name=name,
                    provider=provider, provider_repo_id=provider_repo_id,
                    default_branch=default_branch)
        with self.db.session() as s:
            s.add(repo)
        return repo

    def get(self, repo_id: str) -> Optional[Repo]:
        with self.db.session() as s:
            return s.get(Repo, repo_id)

    def list(self, tenant_id: str) -> List[Repo]:
        with self.db.session() as s:
            return list(s.scalars(select(Repo).where(Repo.tenant_id == tenant_id)
                                  .order_by(Repo.name.asc())))

    def list_for_project(self, tenant_id: str, project_id: str) -> List[Repo]:
        with self.db.session() as s:
            return list(s.scalars(select(Repo).where(Repo.tenant_id == tenant_id,
                                                     Repo.project_id == project_id)
                                  .order_by(Repo.name.asc())))

    def delete(self, tenant_id: str, repo_id: str) -> bool:
        with self.db.session() as s:
            repo = s.get(Repo, repo_id)
            if repo is None or repo.tenant_id != tenant_id:
                return False
            s.delete(repo)
            return True

    def mark_scanned(self, repo_id: str, *, version: str) -> None:
        with self.db.session() as s:
            repo = s.get(Repo, repo_id)
            if repo is not None:
                repo.last_scanned_at = now()
                repo.last_scan_version = version

    def attach(self, tenant_id: str, project_id: str, repo_id: str) -> bool:
        """Both the project and the repo must belong to ``tenant_id``."""
        with self.db.session() as s:
            project = s.get(Project, project_id)
            repo = s.get(Repo, repo_id)
            if project is None or project.tenant_id != tenant_id:
                return False
            if repo is None or repo.tenant_id != tenant_id:
                return False
            repo.project_id = project_id
            return True

    def detach(self, tenant_id: str, repo_id: str) -> bool:
        with self.db.session() as s:
            repo = s.get(Repo, repo_id)
            if repo is None or repo.tenant_id != tenant_id:
                return False
            repo.project_id = None
            return True


class IntegrationRepository(Repository):

    def list(self, tenant_id: str) -> List[Integration]:
        with self.db.session() as s:
            return list(s.scalars(select(Integration).where(Integration.tenant_id == tenant_id)
                                  .order_by(Integration.provider.asc())))

    def get(self, tenant_id: str, provider: str) -> Optional[Integration]:
        with self.db.session() as s:
            return s.scalar(select(Integration).where(Integration.tenant_id == tenant_id,
                                                      Integration.provider == provider))

    def upsert(self, *, tenant_id: str, provider: str, access_token: str,
               refresh_token: Optional[str] = None, user_login: Optional[str] = None,
               scopes: Optional[str] = None, expires_at: Optional[int] = None) -> Integration:
        """Reconnecting overwrites the tokens and resets ``connected_at``."""
        with self.db.session() as s:
            row = s.scalar(select(Integration).where(Integration.tenant_id == tenant_id,
                                                     Integration.provider == provider))
            if row is None:
                row = Integration(tenant_id=tenant_id, provider=provider)
                s.add(row)
            row.access_token = access_token
            row.refresh_token = refresh_token
            row.user_login = user_login
            row.scopes = scopes
            row.expires_at = expires_at
            row.connected_at = now()
            return row

    def update_tokens(self, integration_id: str, *, access_token: str,
                      refresh_token: Optional[str],
                      expires_at: Optional[int]) -> Optional[Integration]:
        """Store a refreshed token pair; ``connected_at`` is kept."""
        with self.db.session() as s:
            row = s.get(Integration, integration_id)
            if row is None:
                return None
            row.access_token = access_token
            row.refresh_token = refresh_token
            row.expires_at = expires_at
            return row

    def delete(self, tenant_id: str, provider: str) -> bool:
        with self.db.session() as s:
            row = s.scalar(select(Integration).where(Integration.tenant_id == tenant_id,
                                                     Integration.provider == provider))
            if row is None:
                return False
            s.delete(row)
            return True
