"""Combine the full-text and semantic rankings of documents."""

from dataclasses import dataclass
from uuid import UUID

RRF_K = 60


@dataclass(frozen=True)
class FusedHit:
    document_id: UUID
    score: float
    full_text_match: bool


def fuse(full_text: list[UUID], semantic: list[tuple[UUID, float]], limit: int) -> list[FusedHit]:
    """Merge two best-first rankings with Reciprocal Rank Fusion.

    Only ranks are added up, so `ts_rank` and cosine similarity never share a scale. Equal
    scores are common (first place in just one list is always 1/61); a literal match then
    wins, followed by higher similarity, followed by id to keep the order stable.
    """
    similarity = dict(semantic)
    scores: dict[UUID, float] = {}
    for ranking in (full_text, [document_id for document_id, _ in semantic]):
        for rank, document_id in enumerate(ranking, start=1):
            scores[document_id] = scores.get(document_id, 0.0) + 1 / (RRF_K + rank)

    literal = set(full_text)
    ordered = sorted(
        scores,
        key=lambda d: (-scores[d], d not in literal, -similarity.get(d, 0.0), d),
    )
    return [FusedHit(d, scores[d], d in literal) for d in ordered[:limit]]
