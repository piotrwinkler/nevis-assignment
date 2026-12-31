from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import psycopg
import pytest

JOHN = {"first_name": "John", "last_name": "Doe", "email": "john.doe@neviswealth.com"}


def test_create_and_read_client(api):
    body = {**JOHN, "description": "Retired", "social_links": ["linkedin.com/in/johndoe"]}
    created = api.post("/clients", json=body)
    assert created.status_code == 201
    assert body.items() <= created.json().items()

    read = api.get(created.headers["Location"])
    assert read.status_code == 200
    assert read.json() == created.json()


def test_optional_client_fields_have_defaults(api):
    client = api.post("/clients", json=JOHN).json()
    assert client["description"] is None
    assert client["social_links"] == []


def test_names_are_trimmed(api):
    assert (
        api.post("/clients", json={**JOHN, "first_name": "  John "}).json()["first_name"] == "John"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"first_name": None},
        {"first_name": "   "},
        {"last_name": ""},
        {"email": "not-an-email"},
        {"first_name": "Jo\x00hn"},
        {"description": "a\x00b"},
        {"description": "x" * 5_001},
        {"social_links": "linkedin.com"},
        {"social_links": [" "]},
        {"last_name": "x" * 201},
    ],
)
def test_invalid_client_is_rejected(api, change):
    assert api.post("/clients", json={**JOHN, **change}).status_code == 422


@pytest.mark.parametrize("field", ["first_name", "last_name", "email"])
def test_required_client_fields(api, field):
    body = {key: value for key, value in JOHN.items() if key != field}
    assert api.post("/clients", json=body).status_code == 422


def test_unpaired_surrogate_is_a_client_error(api):
    raw = b'{"first_name": "\\ud800", "last_name": "Doe", "email": "a@example.com"}'
    response = api.post("/clients", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_validation_errors_do_not_repeat_the_input(api):
    response = api.post("/clients", json={**JOHN, "email": "secret-value"})
    assert response.json()["detail"][0]["loc"] == ["body", "email"]
    assert "secret-value" not in response.text


def test_duplicate_email_ignores_case(api):
    assert api.post("/clients", json=JOHN).status_code == 201
    response = api.post("/clients", json={**JOHN, "email": "John.Doe@NevisWealth.com"})
    assert response.status_code == 409


def test_simultaneous_duplicates_create_one_client(api):
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: api.post("/clients", json=JOHN).status_code, range(8)))
    assert sorted(codes) == [201] + [409] * 7


def test_unknown_and_malformed_client_id(api):
    assert api.get(f"/clients/{uuid4()}").status_code == 404
    assert api.get("/clients/123").status_code == 422


def test_create_and_read_document(api, add_client):
    client_id = add_client()
    body = {"title": "Note", "content": "  Line one\n\nLine two\n"}
    created = api.post(f"/clients/{client_id}/documents", json=body)
    assert created.status_code == 201
    document = created.json()
    assert document["client_id"] == client_id
    assert document["content"] == body["content"], "content is stored exactly as sent"
    assert document["created_at"]
    assert api.get(created.headers["Location"]).json() == document


@pytest.mark.parametrize(
    "body",
    [
        {"title": "Note"},
        {"content": "text"},
        {"title": " ", "content": "text"},
        {"title": "Note", "content": " \n "},
        {"title": "Note", "content": "a\x00b"},
        {"title": "x" * 301, "content": "text"},
        {"title": "Note", "content": "x" * 100_001},
    ],
)
def test_invalid_document_is_rejected(api, add_client, body):
    assert api.post(f"/clients/{add_client()}/documents", json=body).status_code == 422


def test_document_for_unknown_client(api):
    response = api.post(f"/clients/{uuid4()}/documents", json={"title": "T", "content": "C"})
    assert response.status_code == 404


@pytest.fixture
def while_embedding(api):
    """Run a callback each time the application embeds text."""
    original = api.app.state.embedder

    def install(callback):
        class Embedder(type(original)):
            def embed(self, texts):
                callback()
                return super().embed(texts)

        api.app.state.embedder = Embedder()

    yield install
    api.app.state.embedder = original


def test_client_removed_while_the_document_is_being_embedded(
    api, database, add_client, while_embedding
):
    client_id = add_client()

    def remove_client():
        with psycopg.connect(database) as connection:
            connection.execute("DELETE FROM clients")

    while_embedding(remove_client)
    response = api.post(f"/clients/{client_id}/documents", json={"title": "T", "content": "C"})
    assert response.status_code == 404


def test_no_connection_is_held_while_embedding(api, add_client, add_document, while_embedding):
    pool = api.app.state.sessions.kw["bind"].pool
    in_use = []
    while_embedding(lambda: in_use.append(pool.checkedout()))
    add_document(add_client(), "T", "C")
    assert in_use == [0]


def test_longest_allowed_document(api, add_client, add_document):
    unique_words = " ".join(f"w{i}" for i in range(20_000))[:100_000]
    add_document(add_client(), "Long", unique_words)


def test_unknown_document(api):
    assert api.get(f"/documents/{uuid4()}").status_code == 404
