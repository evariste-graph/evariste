"""Savings, LLM spend, workspace commits and per-project test database settings."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select

from evariste.db.base import now
from evariste.db.models import (LlmUsage, ProjectPreviewRecipes, ProjectRuntimes, ProjectSavings,
                                ProjectTestDb, SavingsEntry, WorkspaceRevision)
from evariste.repositories.base import Repository, upsert


def month_start(at: Optional[float] = None) -> int:
    """Epoch seconds at 00:00 UTC on the first day of the month."""
    d = datetime.fromtimestamp(at if at is not None else time.time(), tz=timezone.utc)
    return int(datetime(d.year, d.month, 1, tzinfo=timezone.utc).timestamp())


_ZERO = {"tokens_saved": 0, "seconds_saved": 0, "turns": 0, "tool_calls": 0}


class SavingsRepository(Repository):
    """Per-project running totals plus a log of individual turns."""

    def totals(self, tenant_id: str, project_id: str) -> Dict[str, int]:
        with self.db.session() as s:
            row = s.get(ProjectSavings, (tenant_id, project_id))
            return row.totals() if row else dict(_ZERO)

    def totals_by_project(self, tenant_id: str) -> Dict[str, Dict[str, int]]:
        with self.db.session() as s:
            rows = s.scalars(select(ProjectSavings).where(ProjectSavings.tenant_id == tenant_id))
            return {r.project_id: r.totals() for r in rows}

    def add_turn(self, tenant_id: str, project_id: str, *, tokens_saved: int,
                 seconds_saved: int, tool_calls: int) -> Dict[str, int]:
        row = dict(tenant_id=tenant_id, project_id=project_id, tokens_saved=int(tokens_saved),
                   seconds_saved=int(seconds_saved), tool_calls=int(tool_calls), turns=1,
                   updated_at=now())
        with self.db.session() as s:
            upsert(s, ProjectSavings, [row], keys=("tenant_id", "project_id"),
                   update=("updated_at",),
                   add=("tokens_saved", "seconds_saved", "tool_calls", "turns"))
        return self.totals(tenant_id, project_id)

    def log(self, tenant_id: str, project_id: str, *, tokens_saved: int,
            seconds_saved: float, tool_calls: int, tools: Optional[Dict[str, int]] = None,
            question: Optional[str] = None, model: Optional[str] = None,
            files_changed: int = 0, nodes_touched: int = 0,
            snapshot_version: Optional[str] = None,
            detail: Optional[Dict[str, Any]] = None) -> SavingsEntry:
        entry = SavingsEntry(
            id=uuid.uuid4().hex, tenant_id=tenant_id, project_id=project_id,
            question=(question or None) and question[:300], model=model,
            tokens_saved=int(tokens_saved), seconds_saved=float(seconds_saved),
            tool_calls=int(tool_calls), tools=dict(tools or {}),
            files_changed=int(files_changed), nodes_touched=int(nodes_touched),
            snapshot_version=snapshot_version, detail=dict(detail or {}), created_at=now())
        with self.db.session() as s:
            s.add(entry)
        return entry

    def since(self, tenant_id: str, since: int,
              project_ids: Optional[List[str]] = None) -> List[SavingsEntry]:
        """Every logged turn from ``since`` on, oldest first."""
        stmt = select(SavingsEntry).where(SavingsEntry.tenant_id == tenant_id,
                                          SavingsEntry.created_at >= int(since))
        if project_ids is not None:
            stmt = stmt.where(SavingsEntry.project_id.in_(project_ids))
        with self.db.session() as s:
            return list(s.scalars(stmt.order_by(SavingsEntry.created_at)))

    def list(self, tenant_id: str, project_id: str, *, limit: int = 50) -> List[SavingsEntry]:
        with self.db.session() as s:
            return list(s.scalars(select(SavingsEntry)
                                  .where(SavingsEntry.tenant_id == tenant_id,
                                         SavingsEntry.project_id == project_id)
                                  .order_by(SavingsEntry.created_at.desc()).limit(int(limit))))


class LlmUsageRepository(Repository):

    def log(self, tenant_id: str, *, project_id: Optional[str], provider: str, model: str,
            input_tokens: int, output_tokens: int, cost_usd: float, billed_usd: float,
            source: str = "hosted") -> str:
        row = LlmUsage(id=uuid.uuid4().hex, tenant_id=tenant_id, project_id=project_id,
                       provider=provider, model=model, source=source,
                       input_tokens=int(input_tokens), output_tokens=int(output_tokens),
                       cost_usd=float(cost_usd), billed_usd=float(billed_usd), created_at=now())
        with self.db.session() as s:
            s.add(row)
        return row.id

    def since(self, tenant_id: str, since: int,
              source: Optional[str] = None) -> Dict[str, float]:
        """Turns, tokens and billed dollars since an epoch second."""
        stmt = select(func.count(), func.coalesce(func.sum(LlmUsage.input_tokens), 0),
                      func.coalesce(func.sum(LlmUsage.output_tokens), 0),
                      func.coalesce(func.sum(LlmUsage.billed_usd), 0.0)).where(
            LlmUsage.tenant_id == tenant_id, LlmUsage.created_at >= int(since))
        if source is not None:
            stmt = stmt.where(LlmUsage.source == source)
        with self.db.session() as s:
            turns, t_in, t_out, billed = s.execute(stmt).one()
        return {"turns": int(turns), "input_tokens": int(t_in), "output_tokens": int(t_out),
                "billed_usd": round(float(billed), 4)}

    def rows(self, tenant_id: str, since: int, until: Optional[int] = None) -> List[LlmUsage]:
        """Every turn in ``[since, until)``, oldest first."""
        stmt = select(LlmUsage).where(LlmUsage.tenant_id == tenant_id,
                                      LlmUsage.created_at >= int(since))
        if until is not None:
            stmt = stmt.where(LlmUsage.created_at < int(until))
        with self.db.session() as s:
            return list(s.scalars(stmt.order_by(LlmUsage.created_at)))


class RevisionRepository(Repository):
    """Timeline of commits the chat wrote; git stays the source of truth."""

    def put(self, tenant_id: str, project_id: str, repo_name: str, sha: str, message: str,
            snapshot_version: Optional[str] = None) -> WorkspaceRevision:
        with self.db.session() as s:
            row = s.get(WorkspaceRevision, (tenant_id, project_id, repo_name, sha))
            if row is None:
                row = WorkspaceRevision(tenant_id=tenant_id, project_id=project_id,
                                        repo_name=repo_name, sha=sha)
                s.add(row)
            row.message = message or ""
            row.snapshot_version = snapshot_version
            row.created_at = now()
            return row

    def since(self, tenant_id: str, since: int, until: Optional[int] = None) -> List[WorkspaceRevision]:
        """Every commit across the tenant's projects in ``[since, until)``, newest first."""
        stmt = select(WorkspaceRevision).where(WorkspaceRevision.tenant_id == tenant_id,
                                               WorkspaceRevision.created_at >= int(since))
        if until is not None:
            stmt = stmt.where(WorkspaceRevision.created_at < int(until))
        with self.db.session() as s:
            return list(s.scalars(stmt.order_by(WorkspaceRevision.created_at.desc())))

    def list(self, tenant_id: str, project_id: str, repo_name: Optional[str] = None,
             limit: int = 40) -> List[WorkspaceRevision]:
        stmt = select(WorkspaceRevision).where(WorkspaceRevision.tenant_id == tenant_id,
                                               WorkspaceRevision.project_id == project_id)
        if repo_name:
            stmt = stmt.where(WorkspaceRevision.repo_name == repo_name)
        with self.db.session() as s:
            return list(s.scalars(stmt.order_by(WorkspaceRevision.created_at.desc())
                                  .limit(int(limit))))


class TestDbRepository(Repository):

    def get(self, tenant_id: str, project_id: str) -> ProjectTestDb:
        """Stored settings, or the ``generated`` default when none were saved."""
        with self.db.session() as s:
            row = s.get(ProjectTestDb, (tenant_id, project_id))
        return row or ProjectTestDb(tenant_id=tenant_id, project_id=project_id,
                                    mode="generated", env_sealed=None, summary={},
                                    updated_at=0)

    def put(self, tenant_id: str, project_id: str, *, mode: Optional[str] = None,
            env_sealed: Optional[str] = None,
            summary: Optional[Dict[str, Any]] = None,
            brief: Optional[str] = None,
            plan: Optional[Dict[str, Any]] = None) -> ProjectTestDb:
        """Change only the fields passed."""
        with self.db.session() as s:
            row = s.get(ProjectTestDb, (tenant_id, project_id))
            if row is None:
                row = ProjectTestDb(tenant_id=tenant_id, project_id=project_id,
                                    mode="generated", summary={})
                s.add(row)
            if mode is not None:
                row.mode = mode
            if env_sealed is not None:
                row.env_sealed = env_sealed
            if summary is not None:
                row.summary = summary
            if brief is not None:
                row.brief = brief
            if plan is not None:
                row.plan = plan
            row.updated_at = now()
            return row


class PreviewRecipesRepository(Repository):
    """Per-repo hardcoded Live launch commands for a project."""

    def get(self, tenant_id: str, project_id: str) -> Dict[str, Any]:
        with self.db.session() as s:
            row = s.get(ProjectPreviewRecipes, (tenant_id, project_id))
        return dict(row.recipes) if row and row.recipes else {}

    def put_one(self, tenant_id: str, project_id: str, repo: str,
                recipe: Dict[str, Any]) -> Dict[str, Any]:
        with self.db.session() as s:
            row = s.get(ProjectPreviewRecipes, (tenant_id, project_id))
            if row is None:
                row = ProjectPreviewRecipes(
                    tenant_id=tenant_id, project_id=project_id, recipes={},
                )
                s.add(row)
            recipes = dict(row.recipes or {})
            recipes[repo] = recipe
            row.recipes = recipes
            row.updated_at = now()
            return dict(recipes)

    def drop_one(self, tenant_id: str, project_id: str, repo: str) -> Dict[str, Any]:
        with self.db.session() as s:
            row = s.get(ProjectPreviewRecipes, (tenant_id, project_id))
            if row is None:
                return {}
            recipes = dict(row.recipes or {})
            recipes.pop(repo, None)
            row.recipes = recipes
            row.updated_at = now()
            return dict(recipes)


class RuntimesRepository(Repository):
    """Per-project language SDK version overrides."""

    def get(self, tenant_id: str, project_id: str) -> Dict[str, Any]:
        with self.db.session() as s:
            row = s.get(ProjectRuntimes, (tenant_id, project_id))
        return dict(row.runtimes) if row and row.runtimes else {}

    def put(self, tenant_id: str, project_id: str, runtimes: Dict[str, Any]) -> Dict[str, Any]:
        with self.db.session() as s:
            row = s.get(ProjectRuntimes, (tenant_id, project_id))
            if row is None:
                row = ProjectRuntimes(tenant_id=tenant_id, project_id=project_id, runtimes={})
                s.add(row)
            row.runtimes = dict(runtimes or {})
            row.updated_at = now()
            return dict(row.runtimes)
