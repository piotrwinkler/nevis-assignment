"""Clients, documents and document chunks"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.execute("""
        CREATE TABLE clients (
            id           uuid PRIMARY KEY,
            first_name   text NOT NULL,
            last_name    text NOT NULL,
            email        text NOT NULL,
            description  text,
            social_links text[] NOT NULL,
            created_at   timestamptz NOT NULL DEFAULT now(),
            search_text  text NOT NULL GENERATED ALWAYS AS (
                first_name || ' ' || last_name || ' ' || email || ' ' || coalesce(description, '')
            ) STORED
        )
    """)
    op.execute("CREATE UNIQUE INDEX uq_clients_email ON clients (lower(email))")
    op.execute(
        "CREATE INDEX ix_clients_search_text ON clients USING gin (search_text gin_trgm_ops)"
    )

    op.execute("""
        CREATE TABLE documents (
            id                uuid PRIMARY KEY,
            client_id         uuid NOT NULL CONSTRAINT fk_documents_client REFERENCES clients (id),
            title             text NOT NULL,
            content           text NOT NULL,
            created_at        timestamptz NOT NULL DEFAULT now(),
            llm_summary       text,
            llm_summary_model text,
            search_vector     tsvector NOT NULL GENERATED ALWAYS AS (
                setweight(to_tsvector('english', title), 'A') ||
                setweight(to_tsvector('english', content), 'B')
            ) STORED
        )
    """)
    op.execute("CREATE INDEX ix_documents_client_id ON documents (client_id)")
    op.execute("CREATE INDEX ix_documents_search_vector ON documents USING gin (search_vector)")

    # No vector index: similarity is computed exactly, see docs/DESIGN.md.
    op.execute("""
        CREATE TABLE document_chunks (
            document_id uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
            position    integer NOT NULL,
            text        text NOT NULL,
            embedding   vector(384) NOT NULL,
            PRIMARY KEY (document_id, position)
        )
    """)


def downgrade() -> None:
    op.execute("DROP TABLE document_chunks, documents, clients")
