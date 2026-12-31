"""Text fields that the database can store."""

from typing import Annotated

from pydantic import AfterValidator, StringConstraints


def _reject_nul(value: str) -> str:
    if "\x00" in value:
        raise ValueError("must not contain NUL characters")
    return value


# PostgreSQL cannot store NUL characters; unchecked they would surface as a server error.
StorableText = Annotated[str, AfterValidator(_reject_nul)]
Trimmed = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
    AfterValidator(_reject_nul),
]
