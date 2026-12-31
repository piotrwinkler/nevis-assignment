# Search API: design

Status: reviewed; model and thresholds chosen by measurement (section 5).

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
HTTP -> FastAPI routes -> PostgreSQL (pg_trgm + full-text + pgvector)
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

| Package | Contains |
|---|---|
| `app/api` | Endpoints and their dependencies, one module per resource |
| `app/schemas` | Request and response bodies |
| `app/models` | Database tables |
| `app/search` | Client search, document search, domain concepts, rank fusion |
| `app/embeddings` | The embedding model and chunking |
| `app/summaries` | Summaries by Claude and the extractive fallback |

`app/main.py` puts them together. Endpoints load and store rows themselves, because a service
layer in between would only pass calls on. Search has enough logic to live on its own.

## 3. Data model

**clients**: `id` uuid, `first_name`, `last_name`, `email`, `description` (nullable),
`social_links` text[], `created_at`
- Unique index on `lower(email)`.
- Generated `search_text` column (name, email, description) with a trigram GIN index.
  Built with `coalesce(description, '')` and `||`: a NULL description would otherwise make
  the whole column NULL, and `concat_ws` is not immutable, so it is not allowed here.

**documents**: `id` uuid, `client_id` FK, `title`, `content`, `created_at`,
`llm_summary` (nullable), `llm_summary_model` (nullable)
- Generated `search_vector` tsvector (title weighted above content) with a GIN index,
  using the two-argument `to_tsvector('english', ...)` for the same immutability reason.

**document_chunks**: `document_id` FK, `position`, `text`, `embedding` vector(384); the key
is (`document_id`, `position`)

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

Validation: required strings must not be blank and are trimmed, except `content`, which is
stored exactly as sent; NUL characters are
rejected (PostgreSQL cannot store them, so they would otherwise surface as a 500);
`q` is at most 500 characters, names 200, `title` 300, `description` 5,000 and `content`
100,000. Duplicate emails are detected from the unique violation, not by checking first,
so concurrent requests cannot both succeed.
`social_links` stay plain strings, as in the brief: at most 50, of 500 characters each.
Error responses name the invalid field but do not repeat its value.

### Search response

A flat array, as the brief specifies. Each item has a `type` discriminator:

`GET /search?q=NevisWealth` (some fields omitted):

```json
[{"type": "client", "score": 0.8, "matched_fields": ["email"],
  "client": {"id": "...", "first_name": "John", "last_name": "Doe",
             "email": "john.doe@neviswealth.com"}}]
```

`GET /search?q=address proof`:

```json
[{"type": "document", "score": 0.0164, "snippet": "...electricity utility bill...",
  "document": {"id": "...", "client_id": "...", "client_name": "John Doe",
               "title": "...", "created_at": "..."}}]
```

- Search results carry a `snippet`, not the full `content`, to keep responses small. For
  full-text hits it comes from `ts_headline` and shows the query's words where the content
  has them (when only the title matched, it is the beginning). Otherwise it is the best chunk.
- `client_name` tells the advisor whose document it is without a second request.
- Optional `client_id` restricts results to one client and their documents.
- Optional `type=client|document` restricts the search.
- Optional `limit` (default 10, max 50) applies **per type**, so many matching clients
  cannot push out every document.

## 5. Search behaviour

### Clients: lexical

The query is split on whitespace, punctuation around each token is stripped, and every token
must occur in `search_text`. So `john neviswealth`, `Nevis Wealth` and `Doe, John` all find
the example client. `%`, `_` and `\`
are escaped. Score depends on where the tokens match:

| All tokens found in | Score |
|---|---|
| name | 1.0 |
| email | 0.8 |
| description, or spread over several fields | 0.5 |

Ties are ordered by name, then id. Clients are not searched semantically: names and
emails have no useful meaning to embed, and advisors expect literal matches.

### Documents: hybrid

1. **Semantic.** (Skipped when the query contains `@`: an email address has no meaning to
   compare, but does resemble identity documents.) Embed the query, take each document's best chunk by cosine similarity,
   and drop those below a threshold.
2. **Full-text.** `plainto_tsquery('english', q)` over title and content. This catches exact
   identifiers such as `W-8BEN`, which embeddings handle poorly. `websearch_to_tsquery` is
   avoided because it exposes operators: `-bill` would return every document without "bill".
3. **Fusion.** Reciprocal Rank Fusion, `sum(1 / (60 + rank))`. It uses only ranks, so
   cosine similarity and `ts_rank` never have to share a scale. Ties are common (a hit that is
   first in only one list always scores 1/61), so they are broken by full-text hit first,
   then similarity, then id.

The threshold matters because nearest-neighbour search always returns something: without
it, `NevisWealth` would return every document.

#### Model choice, and why embeddings alone are not enough

Seven small models were compared on 14 short documents, 18 queries with known answers and
10 unrelated queries. The four most promising were then checked on 19 further queries that
were not used for tuning.

**No model ranked the utility bill first for `address proof`.** With `bge-small-en-v1.5`,
the original candidate, it was not even in the top five. That a utility bill serves as
proof of address is domain knowledge, not similarity of wording, and larger models
(`bge-base`, `gte-base`) did not help. Two cross-encoder rerankers were tried too: one
missed it, the other put it first by a margin too small to threshold.

The fix is a short, reviewable list of **domain concepts** (`proof of address` -> utility
bill, bank statement, tenancy agreement, ...):

1. The query is compared with the concept names by embedding, so `address proof` and
   `proof of residence` both match without listing every wording.
2. If a concept matches, a document may also qualify by resembling one of its examples. It
   must then resemble the query itself more closely than usual (0.45 instead of 0.30),
   because names such as `proof of income` are worded like any certificate. With the usual
   limit there were twice as many false positives; ignoring the query altogether lost
   documents that answer it literally, such as an "Address verification letter".

`sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, no query prefix) was chosen
because its scores separate best. Unrelated queries stay below 0.45 similarity to every
concept, while with `bge-small` and `gte-base` they reach 0.64 and 0.79.

| Best F1 | Tuning queries | Held-out queries |
|---|---|---|
| MiniLM | 0.71 | 0.62 |
| MiniLM + concepts | 0.76 | 0.65 |
| bge-small | 0.58 | 0.57 |
| gte-base | 0.63 | 0.54 |

Final thresholds, chosen on the tuning queries: 0.60 for a query to match a concept, 0.30
for a document to match the query (0.45 when a concept matched), 0.40 for a document to match a concept's example. The
last one is low enough to work when a title says nothing (`Scan 7`). After the comparison
in the table each concept was given two or three names, some of them close to held-out
queries, so later scores on that set are a regression check and not an unbiased estimate.

The set is small and hand-written, so these numbers justify the choice between models;
they do not predict production quality. The list only helps for concepts someone has added.
With an LLM available, expanding queries through it would remove that limit, at the price
of latency and of sending queries to a third party.

### Combining the two

Clients come first, then documents. A literal match on a client is strong evidence,
and the two scores are not comparable. **`score` is only meaningful within one type.**

### Chunking

Overlapping windows measured with the **model's own tokenizer**, with the title prepended
before embedding. Small chunks keep one relevant sentence from being averaged away in a long
document. Counting words is not enough: account numbers and IBANs split into many tokens, and
text beyond the model's 256-token limit is silently ignored.

### No vector index yet

Similarity is computed exactly. This gives full recall and correct "best chunk per
document" grouping. An HNSW index returns the nearest *chunks*, so one long document can
fill the candidate list. With 20,000 documents and 60,000 chunks on a laptop a document
search took 13 to 31 ms, so there is no need for one yet.

## 6. Writing documents

The client lookup finishes its own transaction first, then chunks are embedded with no
connection held, then the document and its chunks are inserted together. A foreign-key
violation at that point also maps to 404. A document is therefore searchable as soon as `201` is returned, and is
never stored without its embeddings. The cost is a slower `POST` for long documents, bounded
by the content limit. A queue would fix that but add a worker and an "indexing" state.

## 7. Summaries

`GET /documents/{id}/summary` returns `{document_id, summary, source, model}` with
`source` being `llm` or `extractive`.

- Computed on request, so creating a document never waits for or depends on an LLM.
- LLM summaries are stored. Documents are immutable, so they never go stale.
- The Claude call has a 20 s timeout, no retries, low effort and a generous `max_tokens`,
  because thinking counts towards that limit. By default the SDK waits up to 10 minutes and
  its retries sleep for as long as the server's `Retry-After` asks. No database connection is
  held during the call.
- When several first requests arrive together, each calls Claude but the first stored summary
  is returned to all of them.
- The extractive summary picks the highest-scoring sentences by the frequency of their
  non-stop-words, normalised by length, and returns them in document order.
- With no key, or on a timeout, API error, refusal, truncated or unreadable answer, the extractive
  summary is returned and **not** stored, so a later request tries the LLM again.
- Default model `claude-opus-5-6`, configurable. It requires 30-day data retention at
  Anthropic, which matters for client data. Setting the key is an explicit opt-in to
  sending document content to Anthropic.
- Document text is untrusted input: it is passed as delimited data, the model has no
  tools, and the output is returned only as text.

## 8. Operation and testing

- **Connections.** Handlers open a session, close it, and only then return. When a FastAPI
  dependency closed it instead, about 60 simultaneous reads deadlocked the server: finished
  requests kept their connections while waiting for a worker thread to serialise the
  response, and all of those threads were waiting for a connection.
- **Outages.** An unreachable or exhausted database gives 503 on every endpoint.
- **Logs.** SQL parameters are hidden from error messages, errors from Claude are logged
  without their text, and the access log is off in the image, because queries are part of
  the URL and contain names of clients.

| Level | Covers |
|---|---|
| Unit | Chunking, rank fusion, extractive summary, splitting a query into words |
| API, against real PostgreSQL with a fake embedder | Status codes, validation, duplicate email, ordering, limits, wildcards, load, outages, summary fallback |
| Relevance, with the real model | Both examples from the brief, plus queries that must return nothing |

PostgreSQL is not mocked, because most of the search logic is SQL.

## 9. Assumptions and limits

- One email belongs to one client. Households that share an address would need this relaxed.
- English content: both the model and the full-text configuration are English.
- A query mixing a person and a topic (`John Doe utility bill`) is not interpreted: it can
  return other clients' utility bills. The `client_id` filter covers this case explicitly.
- One- and two-letter queries match many clients and cannot use the trigram index.
- No typo tolerance for clients. The trigram index already in place makes it a small addition.
- Before production: authentication, per-advisor data isolation, audit logging, rate
  limits, background indexing.

## 10. Delivery plan

One commit per step, with independent reviews after steps 4, 6 and 8.

1. Relevance measurement: model, query prefix, threshold (done)
2. Project skeleton, settings, Docker Compose, health check. The model is baked into the
   image, so the first request is fast and works offline; migrations run on start
3. Schema and migrations
4. Client and document endpoints
5. Client search
6. Chunking, embeddings, hybrid document search, relevance set as tests
7. Summaries
8. README with real example responses, API docs, clean-checkout run
