"""Exact Numeric(12,6) money columns (Postgres)

Revision ID: 0016
Revises: 0015
Create Date: 2026-11-28
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "0016"
down_revision: Union[str, None] = "0014"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _is_postgres() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def upgrade() -> None:
    if _is_postgres():
        op.alter_column(
            "llm_usage",
            "cost_usd",
            existing_type=sa.Float(),
            type_=sa.Numeric(precision=12, scale=6),
            existing_nullable=False,
        )
        op.alter_column(
            "llm_usage",
            "billed_usd",
            existing_type=sa.Float(),
            type_=sa.Numeric(precision=12, scale=6),
            existing_nullable=False,
        )


def downgrade() -> None:
    if _is_postgres():
        op.alter_column(
            "llm_usage",
            "billed_usd",
            existing_type=sa.Numeric(precision=12, scale=6),
            type_=sa.Float(),
            existing_nullable=False,
        )
        op.alter_column(
            "llm_usage",
            "cost_usd",
            existing_type=sa.Numeric(precision=12, scale=6),
            type_=sa.Float(),
            existing_nullable=False,
        )
