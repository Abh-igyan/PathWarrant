from pathwarrant.data import Passage
from pathwarrant.graph import EvidenceGraph
from pathwarrant.reader import context, find_answers


def test_find_answers_respects_word_boundaries():
    assert find_answers("Marcia met Marciana. marcia left.", ["Marcia"]) == [(0, 6), (21, 27)]


def test_context_offsets_point_at_each_passage():
    g = EvidenceGraph([Passage(0, "A", "Alpha one."), Passage(1, "B", "Beta two.")])
    text, starts = context(g, "beta?", [1, 0])
    assert text[starts[0] :].startswith("B: Beta") and text[starts[1] :].startswith("A: Alpha")
