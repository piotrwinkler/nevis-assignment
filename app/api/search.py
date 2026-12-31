from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Query

from app.api.dependencies import ConceptsDep, EmbedderDep, SessionsDep
from app.schemas import SearchHit, Trimmed
from app.search.clients import find_clients
from app.search.documents import find_documents

router = APIRouter(tags=["search"])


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
    sessions: SessionsDep,
    embedder: EmbedderDep,
    concepts: ConceptsDep,
    type: Annotated[
        Literal["client", "document"] | None, Query(description="Return only this type")
    ] = None,
    client_id: Annotated[
        UUID | None, Query(description="Return only this client and their documents")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=50, description="Maximum results of each type")] = 10,
) -> list[SearchHit]:
    """Clients come first, because a literal match on a client is strong evidence, followed by
    documents. Each group is ordered best first; scores are not comparable between groups."""
    hits: list[SearchHit] = []
    with sessions() as session:
        if type != "document":
            hits += find_clients(session, q, client_id, limit)
        if type != "client":
            hits += find_documents(session, q, client_id, limit, embedder, concepts)
    return hits
