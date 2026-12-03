"""agent_episodes and diffusion_states: server-side trajectory memory and runtime diffusion

Revision ID: 0014
Revises: 0013
Create Date: 2026-11-18
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "0014"
down_revision: Union[str, None] = "0013"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "agent_episodes",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("tenant_id", sa.String(length=32), nullable=False),
        sa.Column("stream", sa.String(length=120), nullable=True),
        sa.Column("start_snapshot", sa.String(length=64), nullable=True),
        sa.Column("end_snapshot", sa.String(length=64), nullable=True),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("motif", sa.String(length=64), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("predicted_nodes", sa.JSON(), nullable=False),
        sa.Column("tool_calls", sa.JSON(), nullable=False),
        sa.Column("changed_nodes", sa.JSON(), nullable=True),
        sa.Column("precision", sa.Float(), nullable=True),
        sa.Column("recall_rate", sa.Float(), nullable=True),
        sa.Column("created_at", sa.BigInteger(), nullable=False),
        sa.Column("closed_at", sa.BigInteger(), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_agent_episodes")),
    )
    with op.batch_alter_table("agent_episodes", schema=None) as batch_op:
        batch_op.create_index(
            "ix_agent_episodes_tenant_stream",
            ["tenant_id", "stream", "status", "created_at"],
            unique=False,
        )

    op.create_table(
        "diffusion_states",
        sa.Column("tenant_id", sa.String(length=32), nullable=False),
        sa.Column("stream_key", sa.String(length=120), nullable=False),
        sa.Column("total_runs", sa.Integer(), nullable=False),
        sa.Column("edges", sa.JSON(), nullable=False),
        sa.Column("node_df", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("tenant_id", "stream_key", name=op.f("pk_diffusion_states")),
    )


def downgrade() -> None:
    op.drop_table("diffusion_states")
    op.drop_table("agent_episodes")
