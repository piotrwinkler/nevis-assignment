"""What route handlers need. Everything here is created once, in `app.main`."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.concepts import ConceptIndex
from app.embedding import Embedder


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.sessions() as session:
        yield session


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_concepts(request: Request) -> ConceptIndex:
    return request.app.state.concepts


SessionDep = Annotated[Session, Depends(get_session)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
ConceptsDep = Annotated[ConceptIndex, Depends(get_concepts)]
