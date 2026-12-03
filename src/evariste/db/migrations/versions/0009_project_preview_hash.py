"""projects.preview_hash: permanent public Live URL id

Revision ID: 0009
Revises: 0008
Create Date: 2026-11-08
"""
from __future__ import annotations

import secrets
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "0009"
down_revision: Union[str, None] = "0008"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("projects", schema=None) as batch_op:
        batch_op.add_column(sa.Column("preview_hash", sa.String(length=32), nullable=True))
        batch_op.create_index("ix_projects_preview_hash", ["preview_hash"], unique=True)

    # Mint a stable hash for every existing project so Live links never change.
    conn = op.get_bind()
    rows = conn.execute(sa.text("SELECT id FROM projects WHERE preview_hash IS NULL")).fetchall()
    for (pid,) in rows:
        conn.execute(
            sa.text("UPDATE projects SET preview_hash = :h WHERE id = :id"),
            {"h": secrets.token_urlsafe(16)[:22], "id": pid},
        )


def downgrade() -> None:
    with op.batch_alter_table("projects", schema=None) as batch_op:
        batch_op.drop_index("ix_projects_preview_hash")
        batch_op.drop_column("preview_hash")
