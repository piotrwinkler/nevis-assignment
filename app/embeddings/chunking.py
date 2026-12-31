"""Split document text into overlapping windows measured in model tokens."""

import re
from collections.abc import Callable

# Returns the number of model tokens in each of the given strings.
TokenCounter = Callable[[list[str]], list[int]]

# Whitespace-separated words. Longer runs, such as text without spaces, are cut so that no
# single piece can outgrow a window.
_PIECE = re.compile(r"\S{1,40}")


def chunk_text(
    text: str, count_tokens: TokenCounter, *, max_tokens: int, overlap: int
) -> list[str]:
    """Return slices of `text`, each at most `max_tokens` long, that together cover all of it.

    Neighbouring chunks share roughly `overlap` tokens, so a phrase on a border is whole in
    at least one of them.
    """
    spans = [match.span() for match in _PIECE.finditer(text)]
    sizes = count_tokens([text[start:end] for start, end in spans]) if spans else []

    chunks: list[str] = []
    first = 0
    while first < len(spans):
        end, used = first, 0
        while end < len(spans) and (end == first or used + sizes[end] <= max_tokens):
            used += sizes[end]
            end += 1
        chunks.append(text[spans[first][0] : spans[end - 1][1]])
        if end == len(spans):
            break

        following, shared = end, 0
        while following - 1 > first and shared + sizes[following - 1] <= overlap:
            following -= 1
            shared += sizes[following]
        first = following
    return chunks
