"""account profile fields and the payer of each chat turn

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-29 13:20:00
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = '0002'
down_revision: Union[str, None] = '0001'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.add_column(sa.Column('first_name', sa.String(length=100), nullable=True))
        batch_op.add_column(sa.Column('last_name', sa.String(length=100), nullable=True))
        batch_op.add_column(sa.Column('handle', sa.String(length=32), nullable=True))
        batch_op.create_index('uq_users_handle', ['handle'], unique=True,
                              sqlite_where=sa.text('handle IS NOT NULL'),
                              postgresql_where=sa.text('handle IS NOT NULL'))
    # Every row logged before this revision was a hosted turn.
    with op.batch_alter_table('llm_usage', schema=None) as batch_op:
        batch_op.add_column(sa.Column('source', sa.String(length=16), nullable=False,
                                      server_default='hosted'))


def downgrade() -> None:
    with op.batch_alter_table('llm_usage', schema=None) as batch_op:
        batch_op.drop_column('source')
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.drop_index('uq_users_handle')
        batch_op.drop_column('handle')
        batch_op.drop_column('last_name')
        batch_op.drop_column('first_name')
