"""Add missing GIN and foreign key indexes

Revision ID: a4b8c2d9e1f0
Revises: f3a7b9c1d2e5
Create Date: 2026-12-29 17:25:00.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'a4b8c2d9e1f0'
down_revision: Union[str, Sequence[str], None] = 'f3a7b9c1d2e5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add GIN index for full-text search and indexes for foreign keys."""
    op.create_index(
        'ix_documents_search_vector',
        'documents',
        ['search_vector'],
        unique=False,
        postgresql_using='gin',
        if_not_exists=True,
    )
    op.create_index('ix_conversations_workspace_id', 'conversations', ['workspace_id'], if_not_exists=True)
    op.create_index('ix_documents_workspace_id', 'documents', ['workspace_id'], if_not_exists=True)
    op.create_index('ix_messages_conversation_id', 'messages', ['conversation_id'], if_not_exists=True)
    op.create_index('ix_knowledge_graph_conversation_id', 'knowledge_graph', ['conversation_id'], if_not_exists=True)
    op.create_index('ix_knowledge_graph_chunk_id', 'knowledge_graph', ['chunk_id'], if_not_exists=True)
    op.create_index('ix_document_tasks_workspace_id', 'document_tasks', ['workspace_id'], if_not_exists=True)
    op.create_index('ix_document_tasks_conversation_id', 'document_tasks', ['conversation_id'], if_not_exists=True)


def downgrade() -> None:
    """Drop added indexes."""
    op.drop_index('ix_document_tasks_conversation_id', table_name='document_tasks', if_exists=True)
    op.drop_index('ix_document_tasks_workspace_id', table_name='document_tasks', if_exists=True)
    op.drop_index('ix_knowledge_graph_chunk_id', table_name='knowledge_graph', if_exists=True)
    op.drop_index('ix_knowledge_graph_conversation_id', table_name='knowledge_graph', if_exists=True)
    op.drop_index('ix_messages_conversation_id', table_name='messages', if_exists=True)
    op.drop_index('ix_documents_workspace_id', table_name='documents', if_exists=True)
    op.drop_index('ix_conversations_workspace_id', table_name='conversations', if_exists=True)
    op.drop_index('ix_documents_search_vector', table_name='documents', if_exists=True)
