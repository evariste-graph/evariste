"""mark the example project by kind instead of by name

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-29 14:40:00
"""
from __future__ import annotations

import time
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = '0004'
down_revision: Union[str, None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# The text every example row was created with. A renamed example still has it;
# a user's own project called "Évariste" does not.
_EXAMPLE_DESCRIPTION = (
    "This product, scanned on the server. "
    "Open the graph without connecting GitHub."
)


def upgrade() -> None:
    with op.batch_alter_table('projects', schema=None) as batch_op:
        batch_op.add_column(sa.Column('kind', sa.String(length=16), nullable=True))
    with op.batch_alter_table('tenants', schema=None) as batch_op:
        batch_op.add_column(sa.Column('example_seeded_at', sa.BigInteger(), nullable=True))
    op.execute(
        sa.text("UPDATE projects SET kind = 'example' WHERE description = :d")
        .bindparams(d=_EXAMPLE_DESCRIPTION)
    )
    op.execute(
        sa.text("UPDATE tenants SET example_seeded_at = :t WHERE id IN "
                "(SELECT tenant_id FROM projects WHERE kind = 'example')")
        .bindparams(t=int(time.time()))
    )


def downgrade() -> None:
    with op.batch_alter_table('tenants', schema=None) as batch_op:
        batch_op.drop_column('example_seeded_at')
    with op.batch_alter_table('projects', schema=None) as batch_op:
        batch_op.drop_column('kind')
