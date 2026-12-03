"""files joined to chat turns, stored in the database

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-29 14:00:00
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = '0003'
down_revision: Union[str, None] = '0002'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'chat_files',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('tenant_id', sa.String(length=32), nullable=False),
        sa.Column('project_id', sa.String(length=32), nullable=True),
        sa.Column('name', sa.String(length=300), nullable=False),
        sa.Column('kind', sa.String(length=16), nullable=False),
        sa.Column('mime', sa.String(length=100), nullable=False),
        sa.Column('size', sa.Integer(), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('data', sa.LargeBinary(), nullable=False),
        sa.Column('created_at', sa.BigInteger(), nullable=False),
        sa.Column('last_used_at', sa.BigInteger(), nullable=True),
        sa.ForeignKeyConstraint(['project_id'], ['projects.id'],
                                name=op.f('fk_chat_files_project_id_projects'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'],
                                name=op.f('fk_chat_files_tenant_id_tenants'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_chat_files')),
        sa.UniqueConstraint('tenant_id', 'sha256', name=op.f('uq_chat_files_tenant_id_sha256')),
    )
    with op.batch_alter_table('chat_files', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_chat_files_project_id'), ['project_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_chat_files_tenant_id'), ['tenant_id'], unique=False)


def downgrade() -> None:
    with op.batch_alter_table('chat_files', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_chat_files_tenant_id'))
        batch_op.drop_index(batch_op.f('ix_chat_files_project_id'))
    op.drop_table('chat_files')
