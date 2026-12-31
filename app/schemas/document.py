from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from app.schemas.text import StorableText, Trimmed


def _reject_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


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
