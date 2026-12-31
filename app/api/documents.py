from uuid import UUID

from fastapi import APIRouter, HTTPException, Response
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.dependencies import EmbedderDep, SessionsDep
from app.embeddings.embedder import embed_document
from app.models import Client, Document, DocumentChunk
from app.schemas import DocumentCreate, DocumentOut, Problem

router = APIRouter(tags=["documents"])


@router.post(
    "/clients/{client_id}/documents",
    status_code=201,
    response_model=DocumentOut,
    responses={404: {"model": Problem, "description": "No such client"}},
)
def create_document(
    client_id: UUID,
    body: DocumentCreate,
    sessions: SessionsDep,
    embedder: EmbedderDep,
    response: Response,
) -> Document:
    """Store a document and index it. It can be found by search as soon as this returns."""
    with sessions() as session:
        if session.scalar(select(Client.id).where(Client.id == client_id)) is None:
            raise HTTPException(404, "Client not found")

    # Between the sessions: embedding a long document can take seconds.
    chunks = embed_document(embedder, body.title, body.content)
    document = Document(
        client_id=client_id,
        title=body.title,
        content=body.content,
        chunks=[
            DocumentChunk(position=position, text=text, embedding=vector)
            for position, (text, vector) in enumerate(chunks)
        ],
    )
    try:
        with sessions.begin() as session:
            session.add(document)
    except IntegrityError as error:  # the client was removed in the meantime
        raise HTTPException(404, "Client not found") from error
    response.headers["Location"] = f"/documents/{document.id}"
    return document


@router.get(
    "/documents/{document_id}",
    response_model=DocumentOut,
    responses={404: {"model": Problem, "description": "No such document"}},
)
def get_document(document_id: UUID, sessions: SessionsDep) -> Document:
    with sessions() as session:
        document = session.get(Document, document_id)
    if document is None:
        raise HTTPException(404, "Document not found")
    return document
