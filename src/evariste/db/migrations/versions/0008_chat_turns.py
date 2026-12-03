"""chat turns: the question, the streamed trace and the answer, written as the turn runs

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-04 19:40:00
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = '0008'
down_revision: Union[str, None] = '0007'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'chat_turns',
        sa.Column('id', sa.String(length=64), nullable=False),
        sa.Column('tenant_id', sa.String(length=32), nullable=False),
        sa.Column('project_id', sa.String(length=32), nullable=False),
        sa.Column('chat_id', sa.String(length=64), nullable=True),
        sa.Column('question', sa.Text(), nullable=False),
        sa.Column('status', sa.String(length=16), nullable=False),
        sa.Column('trace', sa.JSON(), nullable=False),
        sa.Column('response', sa.JSON(), nullable=True),
        sa.Column('error', sa.Text(), nullable=True),
        sa.Column('created_at', sa.BigInteger(), nullable=False),
        sa.Column('updated_at', sa.BigInteger(), nullable=False),
        sa.ForeignKeyConstraint(['project_id'], ['projects.id'],
                                name=op.f('fk_chat_turns_project_id_projects'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'],
                                name=op.f('fk_chat_turns_tenant_id_tenants'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_chat_turns')),
    )
    with op.batch_alter_table('chat_turns', schema=None) as batch_op:
        batch_op.create_index('ix_chat_turns_chat', ['tenant_id', 'project_id', 'chat_id'],
                              unique=False)


def downgrade() -> None:
    with op.batch_alter_table('chat_turns', schema=None) as batch_op:
        batch_op.drop_index('ix_chat_turns_chat')
    op.drop_table('chat_turns')
