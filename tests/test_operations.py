"""Behaviour under load, on failures, and what ends up in the logs."""

import logging
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

from .conftest import FakeEmbedder


def test_health(api):
    assert api.get("/health").json() == {"status": "ok"}


def test_more_simultaneous_requests_than_database_connections(api, add_client, add_document):
    """Used to deadlock: requests held a connection while waiting for a worker thread."""
    client_id = add_client()
    document_id = add_document(client_id, "Bill", "electricity bill")
    paths = [f"/clients/{client_id}", f"/documents/{document_id}", "/search?q=bill", "/health"]
    with ThreadPoolExecutor(120) as pool:
        codes = list(pool.map(lambda path: api.get(path).status_code, paths * 30))
    assert set(codes) == {200}


def test_unreachable_database_is_reported_as_unavailable():
    url = "postgresql+psycopg://nevis:nevis@localhost:1/nevis"
    settings = Settings(_env_file=None, database_url=url)
    with TestClient(create_app(settings, FakeEmbedder())) as api:
        assert api.get("/health").status_code == 503
        assert api.get("/search", params={"q": "bill"}).status_code == 503


def test_every_endpoint_documents_the_outage_response(api):
    paths = api.get("/openapi.json").json()["paths"]
    operations = [operation for path in paths.values() for operation in path.values()]
    assert len(operations) == 7
    assert all("503" in operation["responses"] for operation in operations)


def test_database_errors_do_not_expose_client_data(api, database, caplog):
    body = {"first_name": "Jane", "last_name": "Secretname", "email": "jane@example.com"}
    with psycopg.connect(database, autocommit=True) as connection:
        connection.execute("ALTER TABLE clients RENAME TO clients_away")
        try:
            with pytest.raises(Exception) as error, caplog.at_level(logging.DEBUG):
                api.post("/clients", json=body)
        finally:
            connection.execute("ALTER TABLE clients_away RENAME TO clients")
    assert "Secretname" not in str(error.value)
    assert "Secretname" not in caplog.text
