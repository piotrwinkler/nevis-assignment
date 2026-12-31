"""Domain knowledge that embedding models lack.

A utility bill is not *worded* like "proof of address"; it is *used* as one. Each concept
lists the names advisors use for it and the kinds of document that satisfy it. Queries are
matched to the names by embedding similarity, so close variants need no entry of their own.
"""

from dataclasses import dataclass

from app.embedding import Embedder


@dataclass(frozen=True)
class Concept:
    names: tuple[str, ...]
    examples: tuple[str, ...]


CONCEPTS: tuple[Concept, ...] = (
    Concept(
        names=("proof of address", "proof of residence", "residency verification"),
        examples=("utility bill", "bank statement", "council tax bill", "tenancy agreement"),
    ),
    Concept(
        names=("proof of identity", "identity document", "photo ID"),
        examples=("passport", "driving licence", "national identity card"),
    ),
    Concept(
        names=("proof of income", "evidence of earnings"),
        examples=("payslip", "tax return", "employment contract"),
    ),
    Concept(
        names=("source of wealth", "source of funds"),
        examples=("sale of property", "inheritance", "business sale agreement"),
    ),
    Concept(
        names=("estate planning", "succession planning"),
        examples=("last will and testament", "trust deed", "power of attorney"),
    ),
)


class ConceptIndex:
    """Finds the concepts a query refers to, by comparing it with their embedded names."""

    def __init__(self, embedder: Embedder, concepts: tuple[Concept, ...] = CONCEPTS) -> None:
        self._entries = [
            (embedder.embed(concept.names), embedder.embed(concept.examples))
            for concept in concepts
        ]

    def examples_for(self, query: list[float], *, threshold: float) -> list[list[float]]:
        """Return the embedded examples of every concept the query matches."""
        return [
            example
            for names, examples in self._entries
            if max(_cosine(query, name) for name in names) >= threshold
            for example in examples
        ]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))  # the vectors have unit length
