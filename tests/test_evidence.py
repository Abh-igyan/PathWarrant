import itertools

import numpy as np

from pathwarrant.data import Passage
from pathwarrant.evidence import FEATURES, compress, rank, select
from pathwarrant.graph import EvidenceGraph
from pathwarrant.lexical import bm25
from pathwarrant.splits import RANGES

P = [
    Passage(0, "Green (album)", "Green is an album by Steve Hillage. It sold well."),
    Passage(1, "Steve Hillage", "He plays guitar. Steve Hillage is married to Miquette Giraudy."),
    Passage(2, "Bananas", "Bananas grow in warm places."),
]
Q = "Who is the spouse of the Green performer?"


def test_select_builds_connected_path():
    ev = select(EvidenceGraph(P), Q, np.array([3.0, 0.0, 0.1]), damping=0.5, k=2)
    assert set(ev.order) == {0, 1}  # graph lifts passage 1 over passage 2
    assert len(ev.features) == len(FEATURES)
    assert ev.features[FEATURES.index("connected")] == 1.0
    assert "Miquette Giraudy" in ev.text


def test_zero_damping_is_ranker_only():
    assert rank(EvidenceGraph(P), Q, np.array([3.0, 0.0, 0.1]), 0).argmax() == 0


def test_compress_keeps_original_order():
    assert compress("A cat. A dog. A fox.", {"fox", "cat"}) == "A cat. A fox."


def test_bm25_prefers_matching_text():
    assert bm25("green album", [p.text for p in P]).argmax() == 0


def test_training_splits_do_not_overlap():
    spans = sorted(RANGES[s][1:] for s in ("ranker", "verifier", "calibration"))
    assert RANGES["threshold"][2] <= RANGES["test"][1]  # both come from the dev file
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(spans))
