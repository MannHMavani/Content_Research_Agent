"""Add conversation_documents join table

Revision ID: f3a7b9c1d2e5
Revises: e8c91a72b3d4
Create Date: 2026-12-29 11:10:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'f3a7b9c1d2e5'
down_revision: Union[str, Sequence[str], None] = 'e8c91a72b3d4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'conversation_documents',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('conversation_id', sa.Integer(), nullable=False),
        sa.Column('document_id', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=True),
        sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['document_id'], ['documents.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('conversation_id', 'document_id', name='uq_conversation_document'),
    )
    op.create_index(
        op.f('ix_conversation_documents_conversation_id'),
        'conversation_documents',
        ['conversation_id'],
        unique=False,
    )
    op.create_index(
        op.f('ix_conversation_documents_document_id'),
        'conversation_documents',
        ['document_id'],
        unique=False,
    )

    op.execute(
        sa.text(
            """
            INSERT INTO conversation_documents (conversation_id, document_id)
            SELECT sub.conv_id, sub.doc_id
            FROM (
                SELECT
                    d.id AS doc_id,
                    d.workspace_id AS workspace_id,
                    CASE
                        WHEN d.metadata_json->>'conversation_id' ~ '^[1-9][0-9]{0,8}$'
                        THEN (d.metadata_json->>'conversation_id')::integer
                        ELSE NULL
                    END AS conv_id
                FROM documents d
            ) sub
            INNER JOIN conversations c
                ON c.id = sub.conv_id
                AND c.workspace_id = sub.workspace_id
            WHERE sub.conv_id IS NOT NULL
            ON CONFLICT (conversation_id, document_id) DO NOTHING
            """
        )
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_conversation_documents_document_id'), table_name='conversation_documents')
    op.drop_index(op.f('ix_conversation_documents_conversation_id'), table_name='conversation_documents')
    op.drop_table('conversation_documents')
