"""Search over clients (literal) and documents (full-text and semantic)."""

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query
from sqlalchemy import ColumnElement, and_, case, func, or_, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import Session, joinedload

from app.concepts import ConceptIndex
from app.dependencies import ConceptsDep, EmbedderDep, SessionDep
from app.embedding import Embedder
from app.fusion import fuse
from app.models import Client, Document, DocumentChunk
from app.schemas import ClientHit, DocumentHit, DocumentListing, SearchHit, Trimmed

# Cosine similarity limits, measured for the embedding model in use (docs/DESIGN.md).
CONCEPT_THRESHOLD = 0.60  # query and concept name
QUERY_THRESHOLD = 0.30  # query and document chunk
EXAMPLE_THRESHOLD = 0.40  # concept example and document chunk

# How deep each document ranking goes before they are merged. Above the largest `limit`.
CANDIDATES = 100
SNIPPET_CHARS = 300

router = APIRouter(tags=["search"])


class ResultType(StrEnum):
    client = "client"
    document = "document"


@router.get("/search")
def search(
    q: Annotated[
        Trimmed,
        Query(
            max_length=500,
            description="What to look for",
            openapi_examples={
                "client": {"summary": "Client by email domain", "value": "NevisWealth"},
                "document": {"summary": "Document by meaning", "value": "address proof"},
            },
        ),
    ],
    session: SessionDep,
    embedder: EmbedderDep,
    concepts: ConceptsDep,
    type: Annotated[ResultType | None, Query(description="Return only this type")] = None,
    client_id: Annotated[
        UUID | None, Query(description="Return only this client and their documents")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=50, description="Maximum results of each type")] = 10,
) -> list[SearchHit]:
    """Clients come first, because a literal match on a client is strong evidence, followed by
    documents. Each group is ordered best first; scores are not comparable between groups."""
    hits: list[SearchHit] = []
    if type != ResultType.document:
        hits += find_clients(session, q, client_id, limit)
    if type != ResultType.client:
        hits += find_documents(session, q, client_id, limit, embedder, concepts)
    return hits


# --- Clients ---------------------------------------------------------------------------------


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


# --- Documents -------------------------------------------------------------------------------


@dataclass(frozen=True)
class SemanticHit:
    document_id: UUID
    similarity: float
    text: str


def find_documents(
    session: Session,
    query: str,
    client_id: UUID | None,
    limit: int,
    embedder: Embedder,
    concepts: ConceptIndex,
) -> list[DocumentHit]:
    full_text = _full_text_ranking(session, query, client_id)
    semantic = _semantic_ranking(session, query, client_id, embedder, concepts)
    fused = fuse(full_text, [(hit.document_id, hit.similarity) for hit in semantic], limit)

    documents = {
        document.id: (document, headline)
        for document, headline in session.execute(
            select(Document, _headline(query))
            .where(Document.id.in_([hit.document_id for hit in fused]))
            .options(joinedload(Document.client))
        )
    }
    best_chunk = {hit.document_id: hit.text for hit in semantic}
    results = []
    for hit in fused:
        document, headline = documents[hit.document_id]
        snippet = headline if hit.full_text_match else _shorten(best_chunk[hit.document_id])
        results.append(
            DocumentHit(
                score=round(hit.score, 4),
                snippet=snippet,
                document=DocumentListing(
                    id=document.id,
                    client_id=document.client_id,
                    client_name=f"{document.client.first_name} {document.client.last_name}",
                    title=document.title,
                    created_at=document.created_at,
                ),
            )
        )
    return results


def _tsquery(query: str) -> ColumnElement:
    # Not `websearch_to_tsquery`: there `-bill` would match every document without "bill".
    return func.plainto_tsquery("english", query)


def _full_text_ranking(session: Session, query: str, client_id: UUID | None) -> list[UUID]:
    tsquery = _tsquery(query)
    statement = (
        select(Document.id)
        .where(Document.search_vector.bool_op("@@")(tsquery))
        .order_by(func.ts_rank(Document.search_vector, tsquery).desc(), Document.id)
        .limit(CANDIDATES)
    )
    if client_id:
        statement = statement.where(Document.client_id == client_id)
    return list(session.scalars(statement))


def _semantic_ranking(
    session: Session,
    query: str,
    client_id: UUID | None,
    embedder: Embedder,
    concepts: ConceptIndex,
) -> list[SemanticHit]:
    """Documents ranked by their best chunk.

    Chunks are compared with the query, or with a concept's examples when the query names a
    concept. Not with both: the wording of "proof of income" is closest to certificates.
    """
    if "@" in query:
        return []  # an email address has no meaning to compare

    [vector] = embedder.embed([query])
    examples = concepts.examples_for(vector, threshold=CONCEPT_THRESHOLD)
    targets, threshold = (examples, EXAMPLE_THRESHOLD) if examples else ([vector], QUERY_THRESHOLD)

    # `least` over one distance per target, so the closest target counts.
    distance = func.least(*(DocumentChunk.embedding.cosine_distance(t) for t in targets))
    similarity = (1 - distance).label("similarity")
    chunks = (
        select(DocumentChunk.document_id, DocumentChunk.text, similarity)
        .where(similarity >= threshold)
        .ext(distinct_on(DocumentChunk.document_id))
        .order_by(DocumentChunk.document_id, similarity.desc(), DocumentChunk.position)
    )
    if client_id:
        chunks = chunks.join(Document).where(Document.client_id == client_id)
    ranked = chunks.subquery()
    statement = (
        select(ranked.c.document_id, ranked.c.similarity, ranked.c.text)
        .order_by(ranked.c.similarity.desc(), ranked.c.document_id)
        .limit(CANDIDATES)
    )
    return [SemanticHit(*row) for row in session.execute(statement)]


def _headline(query: str) -> ColumnElement[str]:
    options = 'MaxFragments=1, MinWords=15, MaxWords=40, StartSel="", StopSel=""'
    return func.ts_headline("english", Document.content, _tsquery(query), options)


def _shorten(text: str) -> str:
    if len(text) <= SNIPPET_CHARS:
        return text
    return text[: SNIPPET_CHARS - 1].rsplit(maxsplit=1)[0] + "…"
