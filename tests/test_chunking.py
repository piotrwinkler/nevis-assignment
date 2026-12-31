from app.embeddings.chunking import chunk_text


def one_per_word(words: list[str]) -> list[int]:
    return [1 for _ in words]


def one_per_character(words: list[str]) -> list[int]:
    """The worst case for real tokenizers: numbers and codes split into many tokens."""
    return [len(word) for word in words]


def test_short_text_is_one_chunk():
    assert chunk_text(" a short\nnote ", one_per_word, max_tokens=10, overlap=2) == [
        "a short\nnote"
    ]


def test_blank_text_gives_no_chunks():
    assert chunk_text("  \n ", one_per_word, max_tokens=10, overlap=2) == []


def test_windows_overlap_and_cover_everything():
    text = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_text(text, one_per_word, max_tokens=10, overlap=2)
    assert [len(c.split()) for c in chunks] == [10, 10, 9]
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]
    assert {w for c in chunks for w in c.split()} == set(text.split())


def test_no_extra_chunk_when_text_fits_exactly():
    text = " ".join(f"w{i}" for i in range(10))
    assert chunk_text(text, one_per_word, max_tokens=10, overlap=2) == [text]


def test_limit_counts_tokens_not_words():
    text = " ".join(["12345678"] * 20)
    chunks = chunk_text(text, one_per_character, max_tokens=50, overlap=10)
    assert all(len(c.replace(" ", "")) <= 50 for c in chunks)
    assert len(chunks) > 1


def test_text_without_spaces_is_covered_and_bounded():
    text = "".join(chr(ord("a") + i % 26) for i in range(500))
    chunks = chunk_text(text, one_per_character, max_tokens=100, overlap=0)
    assert "".join(chunks) == text
    assert all(len(c) <= 100 for c in chunks)
