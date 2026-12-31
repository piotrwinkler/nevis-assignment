from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import ARRAY, Computed, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base

# Generated columns need immutable, NULL-safe expressions: `concat_ws` is not immutable, and
# a NULL description would turn the whole value into NULL.
CLIENT_SEARCH_TEXT = (
    "first_name || ' ' || last_name || ' ' || email || ' ' || coalesce(description, '')"
)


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
