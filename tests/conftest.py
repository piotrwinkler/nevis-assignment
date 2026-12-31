import os
import re
import zlib
from collections.abc import Iterator, Sequence

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import make_url

from app.config import Settings
from app.embeddings.chunking import chunk_text
from app.main import create_app
from app.models import EMBEDDING_DIMENSIONS

DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://nevis:nevis@localhost:5433/nevis_test"
)


class FakeEmbedder:
    """Texts are similar when they share words. Fast and repeatable.

    Words are hashed into a few hundred slots, so two unrelated words occasionally collide.
    """

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * EMBEDDING_DIMENSIONS
            for word in set(re.findall(r"\w+", text.lower())):
                vector[zlib.crc32(word.encode()) % EMBEDDING_DIMENSIONS] = 1.0
            length = sum(x * x for x in vector) ** 0.5
            vectors.append([x / length for x in vector] if length else [1.0, *vector[1:]])
        return vectors

    def split(self, text: str, *, max_tokens: int, overlap: int = 0) -> list[str]:
        return chunk_text(
            text, lambda words: [1 for _ in words], max_tokens=max_tokens, overlap=overlap
        )


@pytest.fixture(scope="session")
def database() -> str:
    """Create the test database if needed and bring its schema up to date."""
    url = make_url(DATABASE_URL)
    assert url.database.endswith("_test"), "tests delete all rows; use a *_test database"
    server = url.set(drivername="postgresql", database="postgres")
    with psycopg.connect(server.render_as_string(hide_password=False), autocommit=True) as c:
        exists = c.execute("SELECT 1 FROM pg_database WHERE datname = %s", [url.database])
        if exists.fetchone() is None:
            c.execute(
                psycopg.sql.SQL("CREATE DATABASE {}").format(psycopg.sql.Identifier(url.database))
            )
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", DATABASE_URL)
    command.upgrade(config, "head")
    return url.set(drivername="postgresql").render_as_string(hide_password=False)


@pytest.fixture(scope="session")
def app_client(database: str) -> Iterator[TestClient]:
    settings = Settings(_env_file=None, database_url=DATABASE_URL, anthropic_api_key=None)
    with TestClient(create_app(settings, FakeEmbedder())) as client:
        yield client


@pytest.fixture
def api(app_client: TestClient, database: str) -> TestClient:
    """The API on an empty database."""
    with psycopg.connect(database) as connection:
        connection.execute("TRUNCATE clients CASCADE")
    return app_client


@pytest.fixture
def add_client(api: TestClient):
    def add(first_name: str = "John", last_name: str = "Doe", email: str = "", **fields) -> str:
        email = email or f"{first_name}.{last_name}@example.com".lower()
        body = {"first_name": first_name, "last_name": last_name, "email": email, **fields}
        response = api.post("/clients", json=body)
        assert response.status_code == 201, response.text
        return response.json()["id"]

    return add


@pytest.fixture
def add_document(api: TestClient):
    def add(client_id: str, title: str, content: str) -> str:
        response = api.post(
            f"/clients/{client_id}/documents", json={"title": title, "content": content}
        )
        assert response.status_code == 201, response.text
        return response.json()["id"]

    return add
