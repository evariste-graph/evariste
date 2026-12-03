"""Per-project bookkeeping: savings, LLM spend, workspace commits, test DB."""
from __future__ import annotations

from typing import Any, Dict, Optional

from sqlalchemy import JSON, BigInteger, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from evariste.db.base import Base, USD_TYPE, created_at, now


class ProjectSavings(Base):
    """Running totals of what the graph saved a project's agent."""

    __tablename__ = "project_savings"

    tenant_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    tokens_saved: Mapped[int] = mapped_column(BigInteger, default=0)
    seconds_saved: Mapped[int] = mapped_column(BigInteger, default=0)
    turns: Mapped[int] = mapped_column(Integer, default=0)
    tool_calls: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[int] = mapped_column(BigInteger, default=now, onupdate=now)

    def totals(self) -> Dict[str, int]:
        return {"tokens_saved": int(self.tokens_saved), "seconds_saved": int(self.seconds_saved),
                "turns": int(self.turns), "tool_calls": int(self.tool_calls)}


class SavingsEntry(Base):
    """One agent turn that leaned on the graph, with its breakdown."""

    __tablename__ = "savings_log"
    __table_args__ = (Index("ix_savings_log_project", "tenant_id", "project_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(32))
    project_id: Mapped[str] = mapped_column(String(32))
    question: Mapped[Optional[str]] = mapped_column(String(300))
    model: Mapped[Optional[str]] = mapped_column(String(120))
    tokens_saved: Mapped[int] = mapped_column(BigInteger, default=0)
    seconds_saved: Mapped[float] = mapped_column(Float, default=0.0)
    tool_calls: Mapped[int] = mapped_column(Integer, default=0)
    tools: Mapped[Dict[str, int]] = mapped_column(JSON, default=dict)
    files_changed: Mapped[int] = mapped_column(Integer, default=0)
    nodes_touched: Mapped[int] = mapped_column(Integer, default=0)
    snapshot_version: Mapped[Optional[str]] = mapped_column(String(64))
    detail: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[int] = created_at()

    def to_dict(self) -> Dict[str, Any]:
        return {c.key: getattr(self, c.key) for c in self.__table__.columns}


class LlmUsage(Base):
    """One chat turn: tokens in and out, cost and billed amount.

    ``source`` is who paid the vendor: ``hosted`` (Évariste's key, billed
    to the tenant), ``byok`` (the user's own key) or ``cursor`` (the
    owner's Cursor plan). Only ``hosted`` rows carry ``billed_usd``."""

    __tablename__ = "llm_usage"
    __table_args__ = (Index("ix_llm_usage_tenant", "tenant_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(32))
    project_id: Mapped[Optional[str]] = mapped_column(String(32))
    provider: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(120))
    source: Mapped[str] = mapped_column(String(16), default="hosted", server_default="hosted")
    input_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    output_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    cost_usd: Mapped[float] = mapped_column(USD_TYPE, default=0.0)
    billed_usd: Mapped[float] = mapped_column(USD_TYPE, default=0.0)
    created_at: Mapped[int] = created_at()


class WorkspaceRevision(Base):
    """A git commit the chat wrote in one repo of a project's checkout."""

    __tablename__ = "workspace_revisions"
    __table_args__ = (
        Index("ix_workspace_revisions_project", "tenant_id", "project_id", "created_at"),
    )

    tenant_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    repo_name: Mapped[str] = mapped_column(String(200), primary_key=True)
    sha: Mapped[str] = mapped_column(String(64), primary_key=True)
    message: Mapped[str] = mapped_column(Text, default="")
    snapshot_version: Mapped[Optional[str]] = mapped_column(String(64))
    created_at: Mapped[int] = created_at()


class ProjectTestDb(Base):
    """Which database a project's previews run against (``generated`` or the user's own)."""

    __tablename__ = "project_test_db"

    tenant_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    mode: Mapped[str] = mapped_column(String(32), default="generated")
    env_sealed: Mapped[Optional[str]] = mapped_column(Text)
    summary: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    # The data environment as the user described it, and what Évariste read in it.
    brief: Mapped[Optional[str]] = mapped_column(Text)
    plan: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON)
    updated_at: Mapped[int] = mapped_column(BigInteger, default=now)


class ProjectDatabase(Base):
    """One named database the chat, the SQL console and Live can reach."""

    __tablename__ = "project_databases"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(32), ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[str] = mapped_column(String(32), ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(64))
    engine: Mapped[str] = mapped_column(String(16))
    # ``production`` or ``test``; a test database on a production server is still ``test``.
    kind: Mapped[str] = mapped_column(String(16), default="test")
    # ``open`` runs writes, ``approve`` waits for a click in the chat, ``read`` refuses them.
    policy: Mapped[str] = mapped_column(String(16), default="approve")
    url_sealed: Mapped[str] = mapped_column(Text)
    # ``[{"service": repo name, "var": env var}]``: Live sets ``var`` on ``service``
    # to this database (test only), and a migration of ``service`` targets it.
    bindings: Mapped[list] = mapped_column(JSON, default=list)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[int] = mapped_column(BigInteger, default=now)
    updated_at: Mapped[int] = mapped_column(BigInteger, default=now)


class ProjectDbApproval(Base):
    """A write or migration on a guarded database, waiting for a person."""

    __tablename__ = "project_db_approvals"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(32), ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[str] = mapped_column(String(32), ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    database_id: Mapped[str] = mapped_column(String(32), ForeignKey("project_databases.id", ondelete="CASCADE"))
    # ``sql`` (run ``payload.sql``) or ``migrate`` (run ``payload.command`` in ``payload.repo``).
    action: Mapped[str] = mapped_column(String(16))
    payload: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    reason: Mapped[str] = mapped_column(Text, default="")
    # pending → approved → done | failed, or pending → rejected.
    status: Mapped[str] = mapped_column(String(16), default="pending")
    result: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON)
    requested_by: Mapped[Optional[str]] = mapped_column(String(64))
    decided_by: Mapped[Optional[str]] = mapped_column(String(64))
    created_at: Mapped[int] = mapped_column(BigInteger, default=now)
    decided_at: Mapped[Optional[int]] = mapped_column(BigInteger)


class ProjectPreviewRecipes(Base):
    """Hardcoded Live launch per repo: cmd, cwd, health URL — not one-size detect."""

    __tablename__ = "project_preview_recipes"

    tenant_id: Mapped[str] = mapped_column(String(32), ForeignKey("tenants.id", ondelete="CASCADE"), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(32), ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True)
    # ``{repo_name: {kind, role, cwd, cmd, health_path, source, verified_at, ...}}``
    recipes: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[int] = mapped_column(BigInteger, default=now)


class ProjectRuntimes(Base):
    """Per-project language SDK picks (dotnet / node / python / flutter)."""

    __tablename__ = "project_runtimes"

    tenant_id: Mapped[str] = mapped_column(String(32), ForeignKey("tenants.id", ondelete="CASCADE"), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(32), ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True)
    # ``{language: {version, source}}`` — empty → detect from the checkout.
    runtimes: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[int] = mapped_column(BigInteger, default=now)
