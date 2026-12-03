"""project_test_db.brief / plan: the data environment described in plain words

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-10
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "0011"
down_revision: Union[str, None] = "0010"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("project_test_db", schema=None) as batch_op:
        batch_op.add_column(sa.Column("brief", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("plan", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("project_test_db", schema=None) as batch_op:
        batch_op.drop_column("plan")
        batch_op.drop_column("brief")
