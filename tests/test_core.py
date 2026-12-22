import numpy as np
from sklearn.metrics import roc_auc_score

from pathwarrant.data import Passage, bucket
from pathwarrant.graph import EvidenceGraph, mentions, normalise
from pathwarrant.stats import auroc, bootstrap, ece, exact_match, risk_coverage

P = [
    Passage(0, "Green (album)", "Green is an album by Steve Hillage."),
    Passage(1, "Steve Hillage", "Steve Hillage is married to Miquette Giraudy."),
    Passage(2, "Bananas", "Bananas grow in warm places."),
]


def test_twins_share_a_bucket():
    assert bucket("2hop__1_2", "a") == bucket("2hop__1_2", "a")
    assert bucket("2hop__1_2", "a") != bucket("2hop__1_2", "b")


def test_entities():
    assert normalise("The Green (album)") == "green"
    assert "steve hillage" in mentions("It was made by Steve Hillage.")


def test_names_stop_at_sentence_ends_and_drop_possessives():
    found = mentions("A song by Luke Bryan. It was Pakistan's hit. J. K. Rowling liked it.")
    assert {"luke bryan", "pakistan", "j k rowling"} <= found


def test_graph_reaches_bridge_passage_with_no_word_overlap():
    g = EvidenceGraph(P)
    assert "steve hillage" in g.links(0, 1)
    assert g.links(0, 2) == []
    scores = g.pagerank("Who is the spouse of the Green performer?", np.array([1.0, 0, 0]))
    assert scores[1] > scores[2]
    assert np.isclose(g._to_entity.sum(1), 1).all()


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 500), rng.integers(0, 9, 500)
    assert np.isclose(auroc(y, s), roc_auc_score(y, s))


def test_risk_coverage_and_ece():
    cov, risk = risk_coverage([1, 0, 1], [0.9, 0.1, 0.8])
    assert risk[1] == 0 and np.isclose(risk[-1], 1 / 3) and cov[-1] == 1
    assert ece([1, 0], [1.0, 0.0]) == 0


def test_bootstrap_resamples_groups():
    values = np.array([1.0, 1.0, 0.0, 0.0])
    low, high = bootstrap(lambda i: values[i].mean(), ["a", "a", "b", "b"], n=500)
    assert low == 0 and high == 1


def test_exact_match_ignores_articles_and_case():
    assert exact_match("The Beatles.", ["beatles"])
