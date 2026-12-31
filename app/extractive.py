"""Summary built from the document's own sentences, used when no LLM is available."""

import re
from collections import Counter

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(]?[A-Z0-9])|\n+")
_WORD = re.compile(r"[^\W\d_]{2,}")
_STOP_WORDS = frozenset(
    "a an and any are as at be been but by can do does for from had has have he her his how i if "
    "in into is it its may me my no nor not of on or our she so such than that the their them "
    "then there these they this those to under up was we were what when which who will with "
    "would you your".split()
)


def extractive_summary(text: str, *, max_sentences: int = 3, max_chars: int = 600) -> str:
    """Pick the sentences whose words are most typical of the text, in their original order."""
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    words = [[w for w in _WORD.findall(s.lower()) if w not in _STOP_WORDS] for s in sentences]
    frequency = Counter(w for sentence in words for w in sentence)

    def score(index: int) -> float:
        # Dividing by a minimum of 5 keeps fragments such as "Total." from winning on length.
        return sum(frequency[w] for w in words[index]) / max(len(words[index]), 5)

    best = sorted(range(len(sentences)), key=lambda i: (-score(i), i))[:max_sentences]
    summary = " ".join(sentences[i] for i in sorted(best))
    if len(summary) <= max_chars:
        return summary
    return summary[: max_chars - 1].rsplit(" ", 1)[0] + "…"
