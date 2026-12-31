"""What route handlers need. Everything here is created once, in `app.main`."""

from typing import Annotated, Protocol

from fastapi import Depends, Request
from sqlalchemy.orm import Session, sessionmaker

from app.embeddings.embedder import Embedder
from app.search.concepts import ConceptIndex


class Summarizer(Protocol):
    model: str

    def summarize(self, title: str, content: str) -> str | None: ...


def get_sessions(request: Request) -> sessionmaker[Session]:
    return request.app.state.sessions


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_concepts(request: Request) -> ConceptIndex:
    return request.app.state.concepts


def get_summarizer(request: Request) -> Summarizer | None:
    return request.app.state.summarizer


# Handlers open a session themselves and close it before returning. Were it closed by a
# dependency, a finished request would keep its connection while it waits for a worker thread
# to serialise the response, and those threads may all be waiting for a connection.
SessionsDep = Annotated[sessionmaker[Session], Depends(get_sessions)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
ConceptsDep = Annotated[ConceptIndex, Depends(get_concepts)]
SummarizerDep = Annotated[Summarizer | None, Depends(get_summarizer)]
