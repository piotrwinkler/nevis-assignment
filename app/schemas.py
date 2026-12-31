"""Request and response bodies."""

from datetime import datetime
from typing import Annotated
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
    email: str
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


class Problem(BaseModel):
    detail: str
