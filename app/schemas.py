"""Request and response bodies."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, EmailStr, Field, StringConstraints


def _reject_nul(value: str) -> str:
    if "\x00" in value:
        raise ValueError("must not contain NUL characters")
    return value


def _reject_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


# PostgreSQL cannot store NUL characters; unchecked they would surface as a server error.
StorableText = Annotated[str, AfterValidator(_reject_nul)]
Trimmed = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
    AfterValidator(_reject_nul),
]


class ClientCreate(BaseModel):
    first_name: Annotated[Trimmed, Field(max_length=200, examples=["John"])]
    last_name: Annotated[Trimmed, Field(max_length=200, examples=["Doe"])]
    email: Annotated[EmailStr, Field(examples=["john.doe@neviswealth.com"])]
    description: Annotated[
        StorableText | None,
        Field(max_length=5_000, examples=["Retired engineer, interested in low-risk funds"]),
    ] = None
    social_links: Annotated[
        list[Annotated[Trimmed, Field(max_length=500)]],
        Field(max_length=50, examples=[["https://www.linkedin.com/in/johndoe"]]),
    ] = []


class ClientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    first_name: str
    last_name: str
    email: Annotated[str, Field(json_schema_extra={"format": "email"})]
    description: str | None
    social_links: list[str]
    created_at: datetime


class DocumentCreate(BaseModel):
    title: Annotated[Trimmed, Field(max_length=300, examples=["Electricity statement March"])]
    # Stored exactly as sent, unlike the trimmed fields.
    content: Annotated[
        StorableText,
        AfterValidator(_reject_blank),
        Field(
            min_length=1,
            max_length=100_000,
            examples=["Utility bill for 14 Harbour Street, Bristol. Total due: 84.20 GBP."],
        ),
    ]


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    client_id: UUID
    title: str
    content: str
    created_at: datetime


class SummaryOut(BaseModel):
    document_id: UUID
    summary: str
    source: Annotated[
        Literal["llm", "extractive"],
        Field(description="`extractive`: the document's own key sentences, no LLM involved"),
    ]
    model: Annotated[str | None, Field(description="The LLM used, if any")]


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


class Problem(BaseModel):
    detail: str


class FieldProblem(BaseModel):
    type: str
    loc: list[str | int]
    msg: str


class ValidationProblem(BaseModel):
    detail: list[FieldProblem]
