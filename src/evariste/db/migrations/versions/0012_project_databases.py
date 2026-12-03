"""project_databases / project_db_approvals: named databases the chat can reach

Revision ID: 0012
Revises: 0011
Create Date: 2026-11-11
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "0012"
down_revision: Union[str, None] = "0011"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "project_databases",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("tenant_id", sa.String(32), nullable=False),
        sa.Column("project_id", sa.String(32), nullable=False),
        sa.Column("name", sa.String(64), nullable=False),
        sa.Column("engine", sa.String(16), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("policy", sa.String(16), nullable=False),
        sa.Column("url_sealed", sa.Text(), nullable=False),
        sa.Column("bindings", sa.JSON(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=False),
        sa.Column("created_at", sa.BigInteger(), nullable=False),
        sa.Column("updated_at", sa.BigInteger(), nullable=False),
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"], ondelete="CASCADE",
                                name=op.f("fk_project_databases_tenant_id_tenants")),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE",
                                name=op.f("fk_project_databases_project_id_projects")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_project_databases")),
    )
    op.create_index(op.f("ix_project_databases_tenant_id"), "project_databases", ["tenant_id"])
    op.create_index(op.f("ix_project_databases_project_id"), "project_databases", ["project_id"])
    op.create_table(
        "project_db_approvals",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("tenant_id", sa.String(32), nullable=False),
        sa.Column("project_id", sa.String(32), nullable=False),
        sa.Column("database_id", sa.String(32), nullable=False),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("requested_by", sa.String(64), nullable=True),
        sa.Column("decided_by", sa.String(64), nullable=True),
        sa.Column("created_at", sa.BigInteger(), nullable=False),
        sa.Column("decided_at", sa.BigInteger(), nullable=True),
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"], ondelete="CASCADE",
                                name=op.f("fk_project_db_approvals_tenant_id_tenants")),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE",
                                name=op.f("fk_project_db_approvals_project_id_projects")),
        sa.ForeignKeyConstraint(["database_id"], ["project_databases.id"], ondelete="CASCADE",
                                name=op.f("fk_project_db_approvals_database_id_project_databases")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_project_db_approvals")),
    )
    op.create_index(op.f("ix_project_db_approvals_tenant_id"), "project_db_approvals", ["tenant_id"])
    op.create_index(op.f("ix_project_db_approvals_project_id"), "project_db_approvals", ["project_id"])


def downgrade() -> None:
    op.drop_table("project_db_approvals")
    op.drop_table("project_databases")
