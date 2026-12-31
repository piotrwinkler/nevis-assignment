"""Database tables. Indexes and extensions are defined in the migrations."""

from app.models.base import Base
from app.models.client import Client
from app.models.document import EMBEDDING_DIMENSIONS, Document, DocumentChunk

__all__ = ["EMBEDDING_DIMENSIONS", "Base", "Client", "Document", "DocumentChunk"]
