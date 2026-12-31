from datetime import datetime
from uuid import UUID, uuid4

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import Computed, ForeignKey, func
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base
from app.models.client import Client

# Fixed by the embedding model; changing the model needs a migration and a re-index.
EMBEDDING_DIMENSIONS = 384

DOCUMENT_SEARCH_VECTOR = (
    "setweight(to_tsvector('english', title), 'A') || "
    "setweight(to_tsvector('english', content), 'B')"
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
