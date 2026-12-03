"""initial schema

Revision ID: 0001
Revises: 
Create Date: 2026-10-29 08:32:56.494146
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = '0001'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table('agent_flags',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('stream', sa.String(length=120), nullable=True),
    sa.Column('snapshot_version', sa.String(length=64), nullable=True),
    sa.Column('kind', sa.String(length=32), nullable=False),
    sa.Column('subject', sa.String(length=300), nullable=False),
    sa.Column('detail', sa.Text(), nullable=True),
    sa.Column('tool', sa.String(length=64), nullable=True),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_agent_flags'))
    )
    with op.batch_alter_table('agent_flags', schema=None) as batch_op:
        batch_op.create_index('ix_agent_flags_tenant', ['tenant_id', 'created_at'], unique=False)

    op.create_table('audit_log',
    sa.Column('id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('user_id', sa.String(length=32), nullable=True),
    sa.Column('event', sa.String(length=100), nullable=False),
    sa.Column('ip_hash', sa.String(length=64), nullable=True),
    sa.Column('metadata_json', sa.Text(), nullable=True),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_audit_log'))
    )
    with op.batch_alter_table('audit_log', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_audit_log_created_at'), ['created_at'], unique=False)
        batch_op.create_index(batch_op.f('ix_audit_log_tenant_id'), ['tenant_id'], unique=False)

    op.create_table('llm_usage',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('project_id', sa.String(length=32), nullable=True),
    sa.Column('provider', sa.String(length=32), nullable=False),
    sa.Column('model', sa.String(length=120), nullable=False),
    sa.Column('input_tokens', sa.BigInteger(), nullable=False),
    sa.Column('output_tokens', sa.BigInteger(), nullable=False),
    sa.Column('cost_usd', sa.Float(), nullable=False),
    sa.Column('billed_usd', sa.Float(), nullable=False),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_llm_usage'))
    )
    with op.batch_alter_table('llm_usage', schema=None) as batch_op:
        batch_op.create_index('ix_llm_usage_tenant', ['tenant_id', 'created_at'], unique=False)

    op.create_table('project_savings',
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('project_id', sa.String(length=32), nullable=False),
    sa.Column('tokens_saved', sa.BigInteger(), nullable=False),
    sa.Column('seconds_saved', sa.BigInteger(), nullable=False),
    sa.Column('turns', sa.Integer(), nullable=False),
    sa.Column('tool_calls', sa.Integer(), nullable=False),
    sa.Column('updated_at', sa.BigInteger(), nullable=False),
    sa.PrimaryKeyConstraint('tenant_id', 'project_id', name=op.f('pk_project_savings'))
    )
    op.create_table('project_test_db',
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('project_id', sa.String(length=32), nullable=False),
    sa.Column('mode', sa.String(length=32), nullable=False),
    sa.Column('env_sealed', sa.Text(), nullable=True),
    sa.Column('summary', sa.JSON(), nullable=False),
    sa.Column('updated_at', sa.BigInteger(), nullable=False),
    sa.PrimaryKeyConstraint('tenant_id', 'project_id', name=op.f('pk_project_test_db'))
    )
    op.create_table('savings_log',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('project_id', sa.String(length=32), nullable=False),
    sa.Column('question', sa.String(length=300), nullable=True),
    sa.Column('model', sa.String(length=120), nullable=True),
    sa.Column('tokens_saved', sa.BigInteger(), nullable=False),
    sa.Column('seconds_saved', sa.Float(), nullable=False),
    sa.Column('tool_calls', sa.Integer(), nullable=False),
    sa.Column('tools', sa.JSON(), nullable=False),
    sa.Column('files_changed', sa.Integer(), nullable=False),
    sa.Column('nodes_touched', sa.Integer(), nullable=False),
    sa.Column('snapshot_version', sa.String(length=64), nullable=True),
    sa.Column('detail', sa.JSON(), nullable=False),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_savings_log'))
    )
    with op.batch_alter_table('savings_log', schema=None) as batch_op:
        batch_op.create_index('ix_savings_log_project', ['tenant_id', 'project_id', 'created_at'], unique=False)

    op.create_table('tenants',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('sub_status', sa.String(length=32), nullable=False),
    sa.Column('plan', sa.String(length=32), nullable=False),
    sa.Column('email', sa.String(length=320), nullable=True),
    sa.Column('display_name', sa.String(length=200), nullable=True),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_tenants'))
    )

    op.create_table('workspace_revisions',
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('project_id', sa.String(length=32), nullable=False),
    sa.Column('repo_name', sa.String(length=200), nullable=False),
    sa.Column('sha', sa.String(length=64), nullable=False),
    sa.Column('message', sa.Text(), nullable=False),
    sa.Column('snapshot_version', sa.String(length=64), nullable=True),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.PrimaryKeyConstraint('tenant_id', 'project_id', 'repo_name', 'sha', name=op.f('pk_workspace_revisions'))
    )
    with op.batch_alter_table('workspace_revisions', schema=None) as batch_op:
        batch_op.create_index('ix_workspace_revisions_project', ['tenant_id', 'project_id', 'created_at'], unique=False)

    op.create_table('api_keys',
    sa.Column('key_hash', sa.String(length=64), nullable=False),
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('label', sa.String(length=64), nullable=True),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.Column('last_used_at', sa.BigInteger(), nullable=True),
    sa.Column('revoked_at', sa.BigInteger(), nullable=True),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_api_keys_tenant_id_tenants'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('key_hash', name=op.f('pk_api_keys'))
    )
    with op.batch_alter_table('api_keys', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_api_keys_tenant_id'), ['tenant_id'], unique=False)

    op.create_table('graph_snapshots',
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('version', sa.String(length=64), nullable=False),
    sa.Column('payload', sa.LargeBinary(), nullable=False),
    sa.Column('nodes', sa.Integer(), nullable=False),
    sa.Column('edges', sa.Integer(), nullable=False),
    sa.Column('stream', sa.String(length=120), nullable=True),
    sa.Column('uploaded_at', sa.BigInteger(), nullable=False),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_graph_snapshots_tenant_id_tenants'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('tenant_id', 'version', name=op.f('pk_graph_snapshots'))
    )
    with op.batch_alter_table('graph_snapshots', schema=None) as batch_op:
        batch_op.create_index('ix_graph_snapshots_stream', ['tenant_id', 'stream', 'uploaded_at'], unique=False)
        batch_op.create_index(batch_op.f('ix_graph_snapshots_uploaded_at'), ['uploaded_at'], unique=False)

    op.create_table('integrations',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('provider', sa.String(length=32), nullable=False),
    sa.Column('user_login', sa.String(length=200), nullable=True),
    sa.Column('scopes', sa.String(length=1000), nullable=True),
    sa.Column('access_token', sa.Text(), nullable=False),
    sa.Column('refresh_token', sa.Text(), nullable=True),
    sa.Column('connected_at', sa.BigInteger(), nullable=False),
    sa.Column('expires_at', sa.BigInteger(), nullable=True),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_integrations_tenant_id_tenants'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_integrations')),
    sa.UniqueConstraint('tenant_id', 'provider', name=op.f('uq_integrations_tenant_id_provider'))
    )
    with op.batch_alter_table('integrations', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_integrations_tenant_id'), ['tenant_id'], unique=False)

    op.create_table('projects',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('name', sa.String(length=120), nullable=False),
    sa.Column('description', sa.String(length=4000), nullable=True),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.Column('updated_at', sa.BigInteger(), nullable=True),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_projects_tenant_id_tenants'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_projects')),
    sa.UniqueConstraint('tenant_id', 'name', name=op.f('uq_projects_tenant_id_name'))
    )
    with op.batch_alter_table('projects', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_projects_tenant_id'), ['tenant_id'], unique=False)

    op.create_table('users',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('email', sa.String(length=320), nullable=False),
    sa.Column('password_hash', sa.Text(), nullable=True),
    sa.Column('display_name', sa.String(length=200), nullable=True),
    sa.Column('role', sa.String(length=32), nullable=False),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.Column('last_login_at', sa.BigInteger(), nullable=True),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_users_tenant_id_tenants'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_users')),
    sa.UniqueConstraint('email', name=op.f('uq_users_email'))
    )
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_users_tenant_id'), ['tenant_id'], unique=False)

    op.create_table('edge_annotations',
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('snapshot_ver', sa.String(length=64), nullable=False),
    sa.Column('source_id', sa.Text(), nullable=False),
    sa.Column('target_id', sa.Text(), nullable=False),
    sa.Column('edge_kind', sa.String(length=32), nullable=False),
    sa.Column('label', sa.String(length=120), nullable=False),
    sa.Column('source', sa.String(length=64), nullable=False),
    sa.Column('confidence', sa.Float(), nullable=False),
    sa.Column('notes', sa.Text(), nullable=True),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.ForeignKeyConstraint(['tenant_id', 'snapshot_ver'], ['graph_snapshots.tenant_id', 'graph_snapshots.version'], name=op.f('fk_edge_annotations_tenant_id_graph_snapshots'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('tenant_id', 'snapshot_ver', 'source_id', 'target_id', 'edge_kind', 'label', 'source', name=op.f('pk_edge_annotations'))
    )
    with op.batch_alter_table('edge_annotations', schema=None) as batch_op:
        batch_op.create_index('ix_edge_annotations_source', ['tenant_id', 'snapshot_ver', 'source_id'], unique=False)
        batch_op.create_index('ix_edge_annotations_target', ['tenant_id', 'snapshot_ver', 'target_id'], unique=False)

    op.create_table('node_annotations',
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('snapshot_ver', sa.String(length=64), nullable=False),
    sa.Column('node_id', sa.Text(), nullable=False),
    sa.Column('label', sa.String(length=120), nullable=False),
    sa.Column('source', sa.String(length=64), nullable=False),
    sa.Column('confidence', sa.Float(), nullable=False),
    sa.Column('notes', sa.Text(), nullable=True),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.ForeignKeyConstraint(['tenant_id', 'snapshot_ver'], ['graph_snapshots.tenant_id', 'graph_snapshots.version'], name=op.f('fk_node_annotations_tenant_id_graph_snapshots'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('tenant_id', 'snapshot_ver', 'node_id', 'label', 'source', name=op.f('pk_node_annotations'))
    )
    with op.batch_alter_table('node_annotations', schema=None) as batch_op:
        batch_op.create_index('ix_node_annotations_label', ['tenant_id', 'snapshot_ver', 'label'], unique=False)

    op.create_table('repos',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('tenant_id', sa.String(length=32), nullable=False),
    sa.Column('project_id', sa.String(length=32), nullable=True),
    sa.Column('owner_user_id', sa.String(length=32), nullable=True),
    sa.Column('name', sa.String(length=200), nullable=False),
    sa.Column('provider', sa.String(length=32), nullable=True),
    sa.Column('provider_repo_id', sa.String(length=200), nullable=True),
    sa.Column('default_branch', sa.String(length=100), nullable=False),
    sa.Column('created_at', sa.BigInteger(), nullable=False),
    sa.Column('last_scanned_at', sa.BigInteger(), nullable=True),
    sa.Column('last_scan_version', sa.String(length=64), nullable=True),
    sa.ForeignKeyConstraint(['project_id'], ['projects.id'], name=op.f('fk_repos_project_id_projects'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.id'], name=op.f('fk_repos_tenant_id_tenants'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_repos'))
    )
    with op.batch_alter_table('repos', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_repos_project_id'), ['project_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_repos_tenant_id'), ['tenant_id'], unique=False)



def downgrade() -> None:
    with op.batch_alter_table('repos', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_repos_tenant_id'))
        batch_op.drop_index(batch_op.f('ix_repos_project_id'))

    op.drop_table('repos')
    with op.batch_alter_table('node_annotations', schema=None) as batch_op:
        batch_op.drop_index('ix_node_annotations_label')

    op.drop_table('node_annotations')
    with op.batch_alter_table('edge_annotations', schema=None) as batch_op:
        batch_op.drop_index('ix_edge_annotations_target')
        batch_op.drop_index('ix_edge_annotations_source')

    op.drop_table('edge_annotations')
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_users_tenant_id'))

    op.drop_table('users')
    with op.batch_alter_table('projects', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_projects_tenant_id'))

    op.drop_table('projects')
    with op.batch_alter_table('integrations', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_integrations_tenant_id'))

    op.drop_table('integrations')
    with op.batch_alter_table('graph_snapshots', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_graph_snapshots_uploaded_at'))
        batch_op.drop_index('ix_graph_snapshots_stream')

    op.drop_table('graph_snapshots')
    with op.batch_alter_table('api_keys', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_api_keys_tenant_id'))

    op.drop_table('api_keys')
    with op.batch_alter_table('workspace_revisions', schema=None) as batch_op:
        batch_op.drop_index('ix_workspace_revisions_project')

    op.drop_table('workspace_revisions')
    op.drop_table('tenants')
    with op.batch_alter_table('savings_log', schema=None) as batch_op:
        batch_op.drop_index('ix_savings_log_project')

    op.drop_table('savings_log')
    op.drop_table('project_test_db')
    op.drop_table('project_savings')
    with op.batch_alter_table('llm_usage', schema=None) as batch_op:
        batch_op.drop_index('ix_llm_usage_tenant')

    op.drop_table('llm_usage')
    with op.batch_alter_table('audit_log', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_audit_log_tenant_id'))
        batch_op.drop_index(batch_op.f('ix_audit_log_created_at'))

    op.drop_table('audit_log')
    with op.batch_alter_table('agent_flags', schema=None) as batch_op:
        batch_op.drop_index('ix_agent_flags_tenant')

    op.drop_table('agent_flags')
