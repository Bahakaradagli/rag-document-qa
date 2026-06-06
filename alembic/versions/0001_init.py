"""init schema with pgvector

Revision ID: 0001
Revises:
Create Date: 2024-01-01
"""
from alembic import op
import sqlalchemy as sa

revision = '0001'
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table('documents',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('title', sa.String(255), nullable=False),
        sa.Column('filename', sa.String(255), nullable=False),
        sa.Column('file_type', sa.String(20)),
        sa.Column('file_size_bytes', sa.Integer()),
        sa.Column('status', sa.String(20), default='PROCESSING'),
        sa.Column('total_chunks', sa.Integer()),
        sa.Column('collection', sa.String(100)),
        sa.Column('uploaded_by', sa.String(150)),
        sa.Column('error_message', sa.Text()),
        sa.Column('created_at', sa.DateTime(), server_default=sa.func.now()),
    )

    op.create_table('document_chunks',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('document_id', sa.Integer(), sa.ForeignKey('documents.id', ondelete='CASCADE'), nullable=False),
        sa.Column('chunk_index', sa.Integer(), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('token_count', sa.Integer()),
        sa.Column('embedding', sa.Text()),  # stored as vector(1536)
        sa.Column('created_at', sa.DateTime(), server_default=sa.func.now()),
    )
    op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(1536) USING embedding::vector")
    op.execute("CREATE INDEX ON document_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)")
    op.create_index('ix_chunks_document_id', 'document_chunks', ['document_id'])

    op.create_table('qa_sessions',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('document_id', sa.Integer(), sa.ForeignKey('documents.id', ondelete='SET NULL')),
        sa.Column('collection', sa.String(100)),
        sa.Column('question', sa.Text(), nullable=False),
        sa.Column('answer', sa.Text(), nullable=False),
        sa.Column('source_chunk_ids', sa.Text()),
        sa.Column('model_used', sa.String(100)),
        sa.Column('prompt_tokens', sa.Integer()),
        sa.Column('completion_tokens', sa.Integer()),
        sa.Column('latency_ms', sa.Integer()),
        sa.Column('asked_by', sa.String(150)),
        sa.Column('created_at', sa.DateTime(), server_default=sa.func.now()),
    )
    op.create_index('ix_qa_document_id', 'qa_sessions', ['document_id'])


def downgrade():
    op.drop_table('qa_sessions')
    op.drop_table('document_chunks')
    op.drop_table('documents')
