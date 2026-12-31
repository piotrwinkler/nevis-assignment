# Search API: design

Status: draft, before implementation. Items marked **[to validate]** depend on a
measurement that has not been run yet.

## 1. Goal and scope

Advisors search across clients and their documents with one query.

| Requirement | Approach |
|---|---|
| `NevisWealth` finds `john.doe@neviswealth.com` | Case-insensitive substring match on name, email, description |
| `address proof` finds a document containing "utility bill" | Embedding similarity over document chunks, combined with full-text search |
| Optional: document summary | Claude when an API key is configured, extractive fallback otherwise |

Out of scope: authentication and per-advisor tenancy, update/delete endpoints,
file upload and parsing, hosted deployment. Section 9 covers what production would need.

## 2. Architecture

```
HTTP -> FastAPI routes -> services -> PostgreSQL (pg_trgm + full-text + pgvector)
                             |-> Embedder    (local ONNX model, in process)
                             `-> Summarizer  (Claude, or extractive fallback)
```

| Choice | Why | Alternative rejected |
|---|---|---|
| Python 3.13, FastAPI | Generates OpenAPI 3.1 from the code; good ML tooling | Kotlin: more work for local embeddings |
| PostgreSQL for everything | One transactional store covers substring, full-text and vector search | Elasticsearch or a vector DB: a second store to keep in sync |
| Local embedding model (`fastembed`) | Runs with no API key; client documents stay in the system; repeatable tests | Hosted embeddings: better quality, but needs a key and sends out client data |
| Synchronous SQLAlchemy + psycopg 3 | Embedding is CPU-bound, so async gives little; FastAPI runs sync routes in a thread pool | Async stack: more complexity for no clear gain |

`Embedder` and `Summarizer` are small interfaces, so tests can use fakes and a
provider can be replaced without touching the search code.

## 3. Data model

**clients**: `id` uuid, `first_name`, `last_name`, `email`, `description` (nullable),
`social_links` text[], `created_at`
- Unique index on `lower(email)`.
- Generated `search_text` column (name, email, description) with a trigram GIN index.

**documents**: `id` uuid, `client_id` FK, `title`, `content`, `created_at`,
`llm_summary` (nullable), `llm_summary_model` (nullable)
- Generated `search_vector` tsvector (title weighted above content) with a GIN index.

**document_chunks**: `id`, `document_id` FK, `position`, `text`, `embedding` vector(384)

Alembic manages the schema. The vector dimension is tied to the model, so changing the
model means a migration and a re-index.

## 4. API

The three endpoints from the brief keep their paths and fields. Additions are marked +.

| Endpoint | Success | Errors |
|---|---|---|
| `POST /clients` | 201 + `Location` | 409 duplicate email, 422 |
| + `GET /clients/{id}` | 200 | 404, 422 |
| `POST /clients/{id}/documents` | 201 + `Location` | 404 unknown client, 422 |
| + `GET /documents/{id}` | 200 | 404, 422 |
| + `GET /documents/{id}/summary` | 200 | 404, 422 |
| `GET /search?q=` | 200, `[]` when nothing matches | 422 blank or too long `q` |
| + `GET /health` | 200 | 503 database unreachable |

The two `GET` by id endpoints exist so that `Location` resolves and search results can
be opened. `Client` also gains `created_at`.

Validation: required strings are trimmed and must not be blank; NUL characters are
rejected (PostgreSQL cannot store them, so they would otherwise surface as a 500);
`q` is at most 500 characters, `content` at most 100,000.
`social_links` stay plain strings, as in the brief.

### Search response

A flat array, as the brief specifies. Each item has a `type` discriminator:

```json
[
  {"type": "client", "score": 0.8, "matched_fields": ["email"],
   "client": {"id": "...", "first_name": "John", "email": "john.doe@neviswealth.com"}},
  {"type": "document", "score": 0.0325, "snippet": "...electricity utility bill...",
   "document": {"id": "...", "client_id": "...", "title": "...", "created_at": "..."}}
]
```

- Search results carry a `snippet` (the best chunk), not the full `content`, to keep
  responses small.
- Optional `type=client|document` restricts the search.
- Optional `limit` (default 10, max 50) applies **per type**, so many matching clients
  cannot push out every document.

## 5. Search behaviour

### Clients: lexical

The query is split on whitespace and every token must occur in `search_text`. So
`john neviswealth` and `Nevis Wealth` both find the example client. `%`, `_` and `\`
are escaped. Score depends on where the tokens match:

| All tokens found in | Score |
|---|---|
| name | 1.0 |
| email | 0.8 |
| description, or spread over several fields | 0.5 |

Ties are ordered by name, then id. Clients are not searched semantically: names and
emails have no useful meaning to embed, and advisors expect literal matches.

### Documents: hybrid

1. **Semantic.** Embed the query, take each document's best chunk by cosine similarity,
   and drop those below a threshold.
2. **Full-text.** `websearch_to_tsquery('english', q)` over title and content. This
   catches exact identifiers such as `W-8BEN`, which embeddings handle poorly.
3. **Fusion.** Reciprocal Rank Fusion, `sum(1 / (60 + rank))`. It uses only ranks, so
   cosine similarity and `ts_rank` never have to share a scale.

The threshold matters because nearest-neighbour search always returns something: without
it, `NevisWealth` would return every document. **[to validate]** The model (starting from
`BAAI/bge-small-en-v1.5`, 384 dimensions) and the threshold will be chosen on a small
labelled query set that includes unrelated queries, and that set stays in the repo as a
test.

### Combining the two

Clients come first, then documents. A literal match on a client is strong evidence,
and the two scores are not comparable. **`score` is only meaningful within one type.**

### Chunking

Overlapping windows of about 200 words, with the title prepended before embedding.
Small chunks keep one relevant sentence from being averaged away in a long document, and
stay under the model's 512-token limit, beyond which text is silently ignored.

### No vector index yet

Similarity is computed exactly. This gives full recall and correct "best chunk per
document" grouping. An HNSW index returns the nearest *chunks*, so one long document can
fill the candidate list. It becomes worthwhile when exact scans get too slow; the point
at which that happens has not been measured.

## 6. Writing documents

Chunks are embedded **before** the transaction opens; the document and its chunks are then
inserted together. A document is therefore searchable as soon as `201` is returned, and is
never stored without its embeddings. The cost is a slower `POST` for long documents, bounded
by the content limit. A queue would fix that but add a worker and an "indexing" state.

## 7. Summaries

`GET /documents/{id}/summary` returns `{document_id, summary, source, model}` with
`source` being `llm` or `extractive`.

- Computed on request, so creating a document never waits for or depends on an LLM.
- LLM summaries are stored. Documents are immutable, so they never go stale.
- With no key, or on a timeout, API error, refusal or truncated answer, the extractive
  summary is returned and **not** stored, so a later request tries the LLM again.
- Default model `claude-opus-5-6`, configurable. It requires 30-day data retention at
  Anthropic, which matters for client data. Setting the key is an explicit opt-in to
  sending document content to Anthropic.
- Document text is untrusted input: it is passed as delimited data, the model has no
  tools, and the output is returned only as text.

## 8. Testing

| Level | Covers |
|---|---|
| Unit | Chunking, rank fusion, extractive summary, `LIKE` escaping |
| API, against real PostgreSQL with a fake embedder | Status codes, validation, duplicate email, ordering, limits, empty results, summary fallback |
| Relevance, with the real model | Both examples from the brief, plus queries that must return nothing |

PostgreSQL is not mocked, because most of the search logic is SQL.

## 9. Assumptions and limits

- One email belongs to one client. Households that share an address would need this relaxed.
- English content: both the model and the full-text configuration are English.
- No typo tolerance for clients. The trigram index already in place makes it a small addition.
- Before production: authentication, per-advisor data isolation, audit logging, rate
  limits, background indexing.

## 10. Delivery plan

One commit per step, with independent reviews after steps 3, 5 and 7.

1. Project skeleton, settings, Docker Compose, health check
2. Schema and migrations
3. Client and document endpoints
4. Client search
5. Chunking, embeddings, hybrid document search, relevance set
6. Summaries
7. README with real example responses, API docs, clean-checkout run
