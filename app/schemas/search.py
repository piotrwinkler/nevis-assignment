from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.client import ClientOut


class DocumentListing(BaseModel):
    """A document as listed in search results: no full content, but with its owner's name."""

    id: UUID
    client_id: UUID
    client_name: str
    title: str
    created_at: datetime


class ClientHit(BaseModel):
    type: Literal["client"] = "client"
    score: Annotated[
        float,
        Field(description="1.0 name, 0.8 email, 0.5 otherwise. Not comparable with documents."),
    ]
    matched_fields: Annotated[
        list[Literal["name", "email", "description"]],
        Field(description="Fields that contain at least one word of the query"),
    ]
    client: ClientOut


class DocumentHit(BaseModel):
    type: Literal["document"] = "document"
    score: Annotated[
        float, Field(description="Rank fusion score. Only meaningful relative to other documents.")
    ]
    snippet: Annotated[str, Field(description="The most relevant part of the content")]
    document: DocumentListing


SearchHit = Annotated[ClientHit | DocumentHit, Field(discriminator="type")]
