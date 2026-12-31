"""Literal search over clients."""

import re
from uuid import UUID

from sqlalchemy import ColumnElement, and_, case, or_, select
from sqlalchemy.orm import Session

from app.models import Client
from app.schemas import ClientHit


def find_clients(
    session: Session, query: str, client_id: UUID | None, limit: int
) -> list[ClientHit]:
    """Clients whose name, email and description together contain every word of the query."""
    words = search_words(query)
    if not words:
        return []

    def contains_all(column: ColumnElement[str]) -> ColumnElement[bool]:
        return and_(*(column.icontains(word, autoescape=True) for word in words))

    def contains_any(column: ColumnElement[str]) -> ColumnElement[bool]:
        return or_(*(column.icontains(word, autoescape=True) for word in words))

    name = Client.first_name + " " + Client.last_name
    fields = {"name": name, "email": Client.email, "description": Client.description}
    score = case((contains_all(name), 1.0), (contains_all(Client.email), 0.8), else_=0.5)
    statement = (
        select(Client, score.label("score"), *(contains_any(c) for c in fields.values()))
        .where(contains_all(Client.search_text))
        .order_by(score.desc(), Client.last_name, Client.first_name, Client.id)
        .limit(limit)
    )
    if client_id:
        statement = statement.where(Client.id == client_id)
    return [
        ClientHit(
            score=score,
            matched_fields=[field for field, hit in zip(fields, matched, strict=True) if hit],
            client=client,
        )
        for client, score, *matched in session.execute(statement)
    ]


def search_words(query: str) -> list[str]:
    """Split on whitespace and drop punctuation around each word, so `Doe, John` works."""
    words = (re.sub(r"^[\W_]+|[\W_]+$", "", word) for word in query.split())
    return [word for word in words if word]
