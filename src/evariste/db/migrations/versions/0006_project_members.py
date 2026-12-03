"""project members: one person per project, copied from team grants

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-03 20:30:00
"""
from __future__ import annotations

import secrets
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = '0006'
down_revision: Union[str, None] = '0005'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_LEVEL = {"read": 1, "write": 2}


def upgrade() -> None:
    op.create_table(
        'project_members',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('tenant_id', sa.String(length=32), nullable=False),
        sa.Column('project_id', sa.String(length=32), nullable=False),
        sa.Column('email', sa.String(length=320), nullable=False),
        sa.Column('user_id', sa.String(length=32), nullable=True),
        sa.Column('role', sa.String(length=16), nullable=False),
        sa.Column('can_push_main', sa.Boolean(), nullable=False),
        sa.Column('branches', sa.String(length=1000), nullable=False),
        sa.Column('invited_at', sa.BigInteger(), nullable=False),
        sa.Column('joined_at', sa.BigInteger(), nullable=True),
        sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'],
                                name=op.f('fk_project_members_tenant_id_tenants'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['project_id'], ['projects.id'],
                                name=op.f('fk_project_members_project_id_projects'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'],
                                name=op.f('fk_project_members_user_id_users'), ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_project_members')),
        sa.UniqueConstraint('project_id', 'email', name=op.f('uq_project_members_project_id_email')),
    )
    with op.batch_alter_table('project_members', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_project_members_tenant_id'), ['tenant_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_project_members_project_id'), ['project_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_project_members_email'), ['email'], unique=False)
        batch_op.create_index(batch_op.f('ix_project_members_user_id'), ['user_id'], unique=False)

    # Each team grant becomes one row per person on the team; a person on
    # several teams of a project gets the widest rights of them.
    conn = op.get_bind()
    rows = conn.execute(sa.text(
        "SELECT g.tenant_id, g.project_id, g.role, g.can_push_main, g.branches, "
        "m.email, m.user_id, m.invited_at, m.joined_at "
        "FROM project_grants g JOIN team_members m ON m.team_id = g.team_id")).mappings().all()
    merged: dict = {}
    for r in rows:
        key = (r["project_id"], r["email"])
        have = merged.get(key)
        if have is None:
            merged[key] = dict(r)
            continue
        if _LEVEL.get(r["role"], 1) > _LEVEL.get(have["role"], 1):
            have["role"] = r["role"]
        have["can_push_main"] = bool(have["can_push_main"]) or bool(r["can_push_main"])
        patterns = [p for p in (have["branches"] or "").split(",") if p]
        patterns += [p for p in (r["branches"] or "").split(",") if p and p not in patterns]
        have["branches"] = ",".join(patterns) or "*"
        have["user_id"] = have["user_id"] or r["user_id"]
    for r in merged.values():
        conn.execute(sa.text(
            "INSERT INTO project_members (id, tenant_id, project_id, email, user_id, role, "
            "can_push_main, branches, invited_at, joined_at) VALUES (:id, :tenant_id, "
            ":project_id, :email, :user_id, :role, :can_push_main, :branches, :invited_at, "
            ":joined_at)"),
            {**r, "id": "pmb_" + secrets.token_hex(8), "can_push_main": bool(r["can_push_main"]),
             "role": "write" if r["role"] == "write" else "read"})


def downgrade() -> None:
    op.drop_table('project_members')
