import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anthropic
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from app import clients, documents, search, summaries
from app.concepts import ConceptIndex
from app.config import Settings
from app.dependencies import SessionDep, Summarizer
from app.embedding import Embedder, LocalEmbedder
from app.schemas import Problem

logger = logging.getLogger(__name__)


def _validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
    """The default response without the rejected input.

    Echoing it would copy client data into logs along the way, and fails altogether when the
    input is text that cannot be encoded.
    """
    detail = [{key: e[key] for key in ("type", "loc", "msg")} for e in error.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


def _summarizer(settings: Settings) -> Summarizer | None:
    if settings.anthropic_api_key is None:
        return None
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key.get_secret_value())
    return summaries.ClaudeSummarizer(client, settings.summary_model)


def create_app(settings: Settings | None = None, embedder: Embedder | None = None) -> FastAPI:
    """Build the application. Tests pass their own settings and embedder."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(settings.database_url, pool_pre_ping=True)
        app.state.sessions = sessionmaker(engine, expire_on_commit=False)
        app.state.embedder = embedder or LocalEmbedder(
            settings.embedding_cache_dir, offline=settings.embedding_offline
        )
        app.state.concepts = ConceptIndex(app.state.embedder)
        app.state.summarizer = _summarizer(settings)
        yield
        engine.dispose()

    app = FastAPI(
        title="Nevis Search API",
        version="1.0.0",
        description="Search across wealth-management clients and their documents.",
        lifespan=lifespan,
    )
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.include_router(clients.router)
    app.include_router(documents.router)
    app.include_router(summaries.router)
    app.include_router(search.router)

    @app.get(
        "/health",
        tags=["operations"],
        responses={503: {"model": Problem, "description": "The database is unreachable"}},
    )
    def health(session: SessionDep) -> dict[str, str]:
        try:
            session.execute(text("SELECT 1"))
        except OperationalError as error:
            logger.warning("Health check failed: %s", error)
            raise HTTPException(503, "Database unreachable") from error
        return {"status": "ok"}

    return app


app = create_app()
