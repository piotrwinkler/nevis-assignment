FROM ghcr.io/astral-sh/uv:0.12-python3.13-trixie-slim

WORKDIR /srv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    PATH="/srv/.venv/bin:$PATH" \
    EMBEDDING_CACHE_DIR=/srv/models \
    HF_HUB_DISABLE_XET=1

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# The model becomes part of the image: no download on first use, and no network at run time.
COPY app/__init__.py app/
COPY app/embeddings app/embeddings
RUN python -c "from pathlib import Path; from app.embeddings.embedder import LocalEmbedder; LocalEmbedder(Path('/srv/models'))" \
    && chmod -R a+rX /srv/models
ENV EMBEDDING_OFFLINE=true

COPY alembic.ini ./
COPY migrations migrations
COPY app app

RUN useradd --system --no-create-home api
USER api
EXPOSE 8000
# No access log: search queries are part of the URL and contain names of clients.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --no-access-log"]
