from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.schemas.text import StorableText, Trimmed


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
