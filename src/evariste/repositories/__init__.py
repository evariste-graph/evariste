"""Data access, one repository per domain, behind a single ``Store``.

Call sites read ``store.<domain>.<verb>(…)``:
``store.tenants.create()``, ``store.snapshots.latest()``,
``store.annotations.put()``. Each repository opens its own short session
on the shared :class:`~evariste.db.session.Database`.
"""
from __future__ import annotations

import os
from typing import Optional, Union

from evariste.db.session import DEFAULT_DB_PATH, Database
from evariste.repositories.accounts import (ApiKeyRepository, AuditRepository,
                                            TenantRepository, UserRepository)
from evariste.repositories.chat import ChatTurnRepository
from evariste.repositories.databases import DatabaseRepository, DbApprovalRepository
from evariste.repositories.files import ChatFileRepository
from evariste.repositories.graphs import (AnnotationRepository, DiffusionRepository,
                                          EpisodeRepository, FlagRepository,
                                          GraphSnapshotMeta, SnapshotRepository)
from evariste.repositories.projects import (IntegrationRepository, ProjectRepository,
                                            RepoRepository)
from evariste.repositories.teams import ProjectMemberRepository
from evariste.repositories.usage import (LlmUsageRepository, PreviewRecipesRepository,
                                         RevisionRepository, RuntimesRepository,
                                         SavingsRepository, TestDbRepository, month_start)


class Store:
    """Every repository over one database (SQLite path or Postgres URL)."""

    def __init__(self, db_path: Union[str, os.PathLike, None] = None, *,
                 db: Optional[Database] = None) -> None:
        self.db = db or Database(db_path if db_path is not None else DEFAULT_DB_PATH)
        self.tenants = TenantRepository(self.db)
        self.api_keys = ApiKeyRepository(self.db)
        self.users = UserRepository(self.db)
        self.audit = AuditRepository(self.db)
        self.projects = ProjectRepository(self.db)
        self.repos = RepoRepository(self.db)
        self.integrations = IntegrationRepository(self.db)
        self.snapshots = SnapshotRepository(self.db)
        self.annotations = AnnotationRepository(self.db)
        self.flags = FlagRepository(self.db)
        self.episodes = EpisodeRepository(self.db)
        self.diffusion = DiffusionRepository(self.db)
        self.savings = SavingsRepository(self.db)
        self.llm_usage = LlmUsageRepository(self.db)
        self.revisions = RevisionRepository(self.db)
        self.test_db = TestDbRepository(self.db)
        self.preview_recipes = PreviewRecipesRepository(self.db)
        self.runtimes = RuntimesRepository(self.db)
        self.databases = DatabaseRepository(self.db)
        self.db_approvals = DbApprovalRepository(self.db)
        self.chat_files = ChatFileRepository(self.db)
        self.chat_turns = ChatTurnRepository(self.db)
        self.members = ProjectMemberRepository(self.db)

    def transaction(self):
        """Atomic Unit of Work spanning multiple ``store.<repo>.*`` calls."""
        return self.db.transaction()

    def close(self) -> None:
        self.db.close()


__all__ = ["DEFAULT_DB_PATH", "GraphSnapshotMeta", "Store", "month_start"]
