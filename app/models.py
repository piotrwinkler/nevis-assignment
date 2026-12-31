"""Database tables. Indexes and extensions are defined in the migrations."""

from datetime import datetime
from uuid import UUID, uuid4

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import ARRAY, Computed, ForeignKey, Text, func
from sqlalchemy.dialects.postgresql import TIMESTAMP, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Fixed by the embedding model; changing the model needs a migration and a re-index.
EMBEDDING_DIMENSIONS = 384

# Generated columns need immutable, NULL-safe expressions: `concat_ws` is not immutable, and
# a NULL description would turn the whole value into NULL.
CLIENT_SEARCH_TEXT = (
    "first_name || ' ' || last_name || ' ' || email || ' ' || coalesce(description, '')"
)
DOCUMENT_SEARCH_VECTOR = (
    "setweight(to_tsvector('english', title), 'A') || "
    "setweight(to_tsvector('english', content), 'B')"
)


class Base(DeclarativeBase):
    type_annotation_map = {str: Text, datetime: TIMESTAMP(timezone=True)}  # noqa: RUF012


class Client(Base):
    __tablename__ = "clients"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    first_name: Mapped[str]
    last_name: Mapped[str]
    email: Mapped[str]
    description: Mapped[str | None]
    social_links: Mapped[list[str]] = mapped_column(ARRAY(Text))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    search_text: Mapped[str] = mapped_column(
        Computed(CLIENT_SEARCH_TEXT, persisted=True), deferred=True
    )


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    client_id: Mapped[UUID] = mapped_column(ForeignKey("clients.id"))
    title: Mapped[str]
    content: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    llm_summary: Mapped[str | None]
    llm_summary_model: Mapped[str | None]
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR, Computed(DOCUMENT_SEARCH_VECTOR, persisted=True), deferred=True
    )

    client: Mapped[Client] = relationship()
    chunks: Mapped[list["DocumentChunk"]] = relationship(order_by="DocumentChunk.position")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    document_id: Mapped[UUID] = mapped_column(ForeignKey("documents.id"), primary_key=True)
    position: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str]
    embedding: Mapped[list[float]] = mapped_column(VECTOR(EMBEDDING_DIMENSIONS))
