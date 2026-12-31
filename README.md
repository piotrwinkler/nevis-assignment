# Nevis Search API

Search across wealth-management clients and their documents with one query.

- `NevisWealth` finds the client whose email is `john.doe@neviswealth.com`.
- `address proof` finds a document that only says "utility bill".
- Any document can be summarised, by Claude or, without an API key, from its own key sentences.

Python 3.13, FastAPI, PostgreSQL (`pg_trgm`, full-text search, `pgvector`) and a local
embedding model. The reasoning behind these choices is in [docs/DESIGN.md](docs/DESIGN.md).

## Run it

You need Docker. No API key is required.

```bash
docker compose up --build
```

The first build downloads the dependencies and the embedding model into the image. The API
then listens on <http://localhost:8000>, with interactive documentation at
[/docs](http://localhost:8000/docs) and the OpenAPI 3.1 schema at `/openapi.json`.

To have Claude write the summaries, set a key first. **The content of a document is then sent
to Anthropic when its summary is requested.** Search never sends anything out.

```bash
ANTHROPIC_API_KEY=... docker compose up --build
```

## Try it

Create a client and keep the returned `id`:

```bash
curl -s localhost:8000/clients -H 'Content-Type: application/json' -d '{
  "first_name": "John", "last_name": "Doe", "email": "john.doe@neviswealth.com",
  "description": "Retired engineer, prefers low-risk funds"}'
```

Add a document, with that `id` in place of `CLIENT_ID`:

```bash
curl -s localhost:8000/clients/CLIENT_ID/documents -H 'Content-Type: application/json' -d '{
  "title": "Electricity statement March",
  "content": "City Power & Light. Utility bill for the service period 1 to 31 March. Account holder John Doe, 14 Harbour Street, Bristol. Total amount due 84.20 GBP. Payment is due by 15 April."}'
```

### Find a client by part of an email

```bash
curl -s 'localhost:8000/search?q=NevisWealth'
```

```json
[
  {
    "type": "client",
    "score": 0.8,
    "matched_fields": ["email"],
    "client": {
      "id": "75f1cb3c-dfef-486e-97fc-4c6aa8ca85ca",
      "first_name": "John",
      "last_name": "Doe",
      "email": "john.doe@neviswealth.com",
      "description": "Retired engineer, prefers low-risk funds",
      "social_links": [],
      "created_at": "2026-12-31T11:23:34.784368Z"
    }
  }
]
```

### Find a document by meaning

```bash
curl -s 'localhost:8000/search?q=address%20proof'
```

```json
[
  {
    "type": "document",
    "score": 0.0164,
    "snippet": "City Power & Light. Utility bill for the service period 1 to 31 March. Account holder John Doe, 14 Harbour Street, Bristol. Total amount due 84.20 GBP. Payment is due by 15 April.",
    "document": {
      "id": "222a4010-73a5-471d-89eb-31b54c1cf3e4",
      "client_id": "75f1cb3c-dfef-486e-97fc-4c6aa8ca85ca",
      "client_name": "John Doe",
      "title": "Electricity statement March",
      "created_at": "2026-12-31T11:23:34.829667Z"
    }
  }
]
```

### Nothing relevant

```bash
curl -s 'localhost:8000/search?q=chocolate%20cake'
```

```json
[]
```

### Summarise a document

```bash
curl -s localhost:8000/documents/DOCUMENT_ID/summary
```

```json
{
  "document_id": "222a4010-73a5-471d-89eb-31b54c1cf3e4",
  "summary": "Utility bill for the service period 1 to 31 March. Account holder John Doe, 14 Harbour Street, Bristol. Total amount due 84.20 GBP.",
  "source": "extractive",
  "model": null
}
```

## Endpoints

| Endpoint | Purpose | Status codes |
|---|---|---|
| `POST /clients` | Create a client | 201, 409 email in use, 422 |
| `GET /clients/{client_id}` | Read a client | 200, 404, 422 |
| `POST /clients/{client_id}/documents` | Add a document | 201, 404, 422 |
| `GET /documents/{document_id}` | Read a document with its content | 200, 404, 422 |
| `GET /documents/{document_id}/summary` | Summarise a document | 200, 404, 422 |
| `GET /search` | Search | 200, 422 |
| `GET /health` | Check the service and its database | 200, 503 |

Every endpoint returns 503 when the database is unavailable.

`GET /search` parameters:

| Parameter | Meaning |
|---|---|
| `q` | Required, up to 500 characters |
| `type` | `client` or `document`; both by default |
| `client_id` | Only this client and their documents |
| `limit` | Maximum results **of each type**, 1 to 50, default 10 |

Clients come first, then documents, each group best first. A `score` can only be compared
with others of the same type.

## Settings

| Variable | Default | |
|---|---|---|
| `DATABASE_URL` | local Compose database | SQLAlchemy URL with the `postgresql+psycopg` driver |
| `ANTHROPIC_API_KEY` | not set | Enables summaries by Claude |
| `SUMMARY_MODEL` | `claude-opus-5-6` | Requires 30-day data retention at Anthropic |
| `EMBEDDING_CACHE_DIR` | temporary directory | Where the embedding model is kept |
| `EMBEDDING_OFFLINE` | `false` | Never download the model; `true` in the image |

## Develop

With [uv](https://docs.astral.sh/uv/) installed:

```bash
uv sync
```

```bash
docker compose up -d --wait db
```

```bash
uv run pytest
```

The tests use a separate `nevis_test` database on the same server. `tests/test_relevance.py`
runs with the real embedding model and downloads it once (about 90 MB); skip those tests
with `uv run pytest -m "not relevance"`.

If the model download fails with a 403 behind a proxy, set `HF_HUB_DISABLE_XET=1`.

## Known limits

- There is no authentication: anyone who can reach the API can read every client. Compose
  therefore publishes its ports on localhost only.
- English content only.
- `address proof` works because of a short list of concepts in
  [app/search/concepts.py](app/search/concepts.py). Embedding models alone did not make that
  connection; the measurements are in the design document. Concepts missing from the list
  depend on wording alone.
- A shared word can mislead the model: `software licence` also finds a driving licence.
- `John Doe utility bill` is not split into a person and a topic. Use `client_id` for that.
