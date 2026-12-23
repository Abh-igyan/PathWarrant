"""End-to-end answers on a fixed random sample of answerable test questions.

usage: answer_quality.py [tuned|base]. Same questions either way, so results pair up.
"""

import json
import sys
from pathlib import Path

import numpy as np

from pathwarrant.calibration import Calibrator
from pathwarrant.evidence import select
from pathwarrant.graph import EvidenceGraph
from pathwarrant.reader import BASE, Reader, context
from pathwarrant.splits import load
from pathwarrant.stats import bootstrap, exact_match

test = load("test")
logits = [np.array(r) for r in json.loads(Path("data/cache/ranker_test.json").read_text())]
prob = np.load("data/cache/test_probs.npz")["Verifier_+_ranker_+_graph"]
_, gate = Calibrator.load(Path("results/gate.json"))
rows = [i for i, e in enumerate(test) if e.answerable]
rows = np.random.default_rng(11).choice(rows, min(250, len(rows)), replace=False)
which = sys.argv[1] if len(sys.argv) > 1 else "tuned"
reader, correct = Reader("models/reader" if which == "tuned" else BASE), []
for i in rows:
    e = test[i]
    graph = EvidenceGraph(e.passages)
    ev = select(graph, e.question, logits[i], gate["damping"])
    span, _ = reader.read(e.question, context(graph, e.question, ev.order)[0])
    correct.append(exact_match(span, e.answers))
correct, kept = np.array(correct, float), prob[rows] >= gate["threshold"]
groups = [test[i].qid for i in rows]


def mean_where(mask):
    return lambda i: correct[i][mask[i]].mean() if mask[i].any() else np.nan


report = {"sample": len(rows)}
for name, mask in (("all", np.ones(len(rows), bool)), ("answered", kept), ("withheld", ~kept)):
    f = mean_where(mask)
    report[name] = {
        "n": int(mask.sum()),
        "exact_match": f(np.arange(len(rows))),
        "ci": bootstrap(f, groups),
    }
path = Path("results/metrics.json")
metrics = json.loads(path.read_text())
metrics.setdefault("answers", {})[which] = report
path.write_text(json.dumps(metrics, indent=1, default=float))
print(json.dumps(report, default=float))
