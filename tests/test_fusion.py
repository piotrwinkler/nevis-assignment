from uuid import UUID

from app.search.fusion import fuse

A, B, C = (UUID(int=i) for i in (1, 2, 3))


def ids(hits):
    return [hit.document_id for hit in hits]


def test_document_found_by_both_methods_comes_first():
    hits = fuse([B, A], [(C, 0.9), (A, 0.5)], limit=10)
    assert ids(hits) == [A, B, C]
    assert hits[0].score == 1 / 62 + 1 / 62


def test_literal_match_wins_a_tie():
    hits = fuse([C], [(A, 0.99)], limit=10)
    assert ids(hits) == [C, A]
    assert [h.full_text_match for h in hits] == [True, False]


def test_similarity_then_id_break_remaining_ties():
    # B and C swap ranks between the lists, so their scores are equal and both match literally.
    assert ids(fuse([B, C], [(C, 0.9), (B, 0.4)], limit=10)) == [C, B]
    assert ids(fuse([B, A], [(A, 0.5), (B, 0.5)], limit=10)) == [A, B]


def test_limit_and_empty_input():
    assert ids(fuse([A, B, C], [], limit=2)) == [A, B]
    assert fuse([], [], limit=5) == []
