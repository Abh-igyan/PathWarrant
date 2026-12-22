"""Paired bootstrap comparisons that isolate what the graph and the verifier add."""

import json
from pathlib import Path

import numpy as np

from pathwarrant.evidence import passage_texts
from pathwarrant.graph import EvidenceGraph
from pathwarrant.lexical import bm25
from pathwarrant.splits import load
from pathwarrant.stats import auroc, bootstrap

test = load("test")
saved = np.load("data/cache/test_probs.npz")
y, ids = saved["y"], [e.qid for e in test]
report = {}


def gate_gain(label: str, new: str, old: str) -> None:
    a, b = saved[new], saved[old]
    ci = bootstrap(lambda i: auroc(y[i], a[i]) - auroc(y[i], b[i]), ids)
    report[label] = [auroc(y, a) - auroc(y, b), *ci]


gate_gain(
    "graph signals added to ranker scores (AUROC)", "Ranker_+_graph_signals", "All_ranker_scores"
)
gate_gain(
    "verifier added to ranker + graph (AUROC)",
    "Verifier_+_ranker_+_graph",
    "Ranker_+_graph_signals",
)
gate_gain("ranker + graph added to verifier (AUROC)", "Verifier_+_ranker_+_graph", "Verifier")

gain, answerable = [], [e for e in test if e.answerable]
for e in answerable:
    lex = bm25(e.question, passage_texts(e.passages))
    walk = EvidenceGraph(e.passages).pagerank(e.question, lex)
    gold = [i for i, p in enumerate(e.passages) if p.is_supporting]
    hit = [np.isin(gold, np.argsort(-s, kind="stable")[:4]).mean() for s in (walk, lex)]
    gain.append(hit[0] - hit[1])
gain = np.array(gain)
ci = bootstrap(lambda i: gain[i].mean(), [e.qid for e in answerable])
report["graph added to BM25 (recall@4)"] = [gain.mean(), *ci]

path = Path("results/metrics.json")
metrics = json.loads(path.read_text())
metrics["differences"].update(report)
path.write_text(json.dumps(metrics, indent=1, default=float))
for k, v in report.items():
    print(k, [round(float(x), 4) for x in v])
