"""Local sentence embeddings."""

from collections.abc import Sequence
from copy import copy
from pathlib import Path
from typing import Protocol

from fastembed import TextEmbedding

from app.chunking import chunk_text

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSIONS = 384

# The model reads 256 tokens and silently ignores the rest. The parts below, two special
# tokens and the line break between title and text stay within that.
TITLE_TOKENS = 50
CHUNK_TOKENS = 200
CHUNK_OVERLAP = 40


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one unit-length vector per text."""
        ...

    def split(self, text: str, *, max_tokens: int, overlap: int = 0) -> list[str]:
        """Split text into pieces of at most `max_tokens` model tokens."""
        ...


class LocalEmbedder:
    def __init__(self, cache_dir: Path | None = None, *, offline: bool = False) -> None:
        self._model = TextEmbedding(
            MODEL_NAME,
            cache_dir=str(cache_dir) if cache_dir else None,
            local_files_only=offline,
        )
        # A separate copy: the original must keep truncating, this one must never do so.
        self._tokenizer = copy(self._model.model.tokenizer)
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        self._special_tokens = len(self._tokenizer.encode("").ids)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(list(texts))]

    def split(self, text: str, *, max_tokens: int, overlap: int = 0) -> list[str]:
        return chunk_text(text, self._count_tokens, max_tokens=max_tokens, overlap=overlap)

    def _count_tokens(self, words: list[str]) -> list[int]:
        encodings = self._tokenizer.encode_batch(words)
        return [len(encoding.ids) - self._special_tokens for encoding in encodings]


def embed_document(embedder: Embedder, title: str, content: str) -> list[tuple[str, list[float]]]:
    """Return (chunk text, embedding) pairs. The title gives every chunk its context."""
    heading = next(iter(embedder.split(title, max_tokens=TITLE_TOKENS)), "")
    chunks = embedder.split(content, max_tokens=CHUNK_TOKENS, overlap=CHUNK_OVERLAP)
    vectors = embedder.embed([f"{heading}\n{chunk}" for chunk in chunks])
    return list(zip(chunks, vectors, strict=True))
