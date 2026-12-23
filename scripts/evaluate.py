"""Choose settings on calibration and threshold questions, then report on the test split."""

import argparse
import json
from pathlib import Path

import numpy as np

from pathwarrant.calibration import Calibrator, threshold_for
from pathwarrant.evidence import FEATURES, passage_texts, rank, select
from pathwarrant.graph import EvidenceGraph
from pathwarrant.lexical import bm25
from pathwarrant.scorer import Scorer
from pathwarrant.splits import load
from pathwarrant.stats import auroc, bootstrap, ece, risk_coverage

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int)
parser.add_argument("--root", type=Path, default=Path("."))
parser.add_argument("--budget", type=float, default=0.2, help="max false-answer rate")
args = parser.parse_args()
CACHE, RESULTS = args.root / "data/cache", args.root / "results"
RESULTS.mkdir(exist_ok=True)


def cached(name: str) -> list[np.ndarray]:
    return [np.array(r) for r in json.loads((CACHE / f"{name}.json").read_text())]


def recall(examples, score_rows, k: int) -> np.ndarray:
    """Share of gold passages in the top k, for answerable questions."""
    out = []
    for e, s in zip(examples, score_rows, strict=True):
        if e.answerable:
            top = set(np.argsort(-s, kind="stable")[:k].tolist())
            gold = [i for i, p in enumerate(e.passages) if p.is_supporting]
            out.append(np.mean([i in top for i in gold]))
    return np.array(out)


cal, test = load("calibration", args.limit), load("test", args.limit)
thr = load("threshold", args.limit)
g_cal = [EvidenceGraph(e.passages) for e in cal]
g_test = [EvidenceGraph(e.passages) for e in test]
g_thr = [EvidenceGraph(e.passages) for e in thr]
l_thr = cached("ranker_threshold")
y_thr = np.array([e.answerable for e in thr], int)
l_cal, l_test, l_base = cached("ranker_calibration"), cached("ranker_test"), cached("base_test")
y_cal = np.array([e.answerable for e in cal], int)
y = np.array([e.answerable for e in test], int)
ids = [e.qid for e in test]


def ranked(graphs, examples, logits, d):
    return [rank(g, e.question, s, d) for g, e, s in zip(graphs, examples, logits, strict=True)]


# --- choices made on calibration only -------------------------------------------------
grid = {
    d: float(recall(cal, ranked(g_cal, cal, l_cal, d), 4).mean()) for d in (0, 0.1, 0.3, 0.5, 0.7)
}
damping = max(grid, key=grid.get)
graph_damping = max((d for d in grid if d), key=grid.get)  # best setting that uses the graph
print("calibration recall@4 by damping", grid, "->", damping, flush=True)

# --- retrieval ------------------------------------------------------------------------
lex = [bm25(e.question, passage_texts(e.passages)) for e in test]
runs = {
    "BM25": lex,
    "BM25 + graph": [g.pagerank(e.question, s) for g, e, s in zip(g_test, test, lex, strict=True)],
    "Pretrained ranker": ranked(g_test, test, l_base, 0),
    "Fine-tuned ranker": ranked(g_test, test, l_test, 0),
    "Fine-tuned ranker + graph": ranked(g_test, test, l_test, graph_damping),
}
ans_ids = [e.qid for e in test if e.answerable]
retrieval = {}
for name, rows in runs.items():
    at4 = recall(test, rows, 4)
    retrieval[name] = {
        "recall@4": at4.mean(),
        "ci": bootstrap(lambda i, v=at4: v[i].mean(), ans_ids),
        "all_gold@4": (at4 == 1).mean(),
    }
a, b = (recall(test, runs[n], 4) for n in ("Fine-tuned ranker + graph", "Fine-tuned ranker"))
c = recall(test, runs["Pretrained ranker"], 4)
differences = {
    "graph effect on fine-tuned recall@4": [
        (a - b).mean(),
        *bootstrap(lambda i: (a - b)[i].mean(), ans_ids),
    ],
    "fine-tuning effect on recall@4": [
        (b - c).mean(),
        *bootstrap(lambda i: (b - c)[i].mean(), ans_ids),
    ],
}

# --- should we answer? ----------------------------------------------------------------
verifier = Scorer(args.root / "models/verifier", max_length=None)


def signals(graphs, examples, logits, d):
    ev = [select(g, e.question, s, d) for g, e, s in zip(graphs, examples, logits, strict=True)]
    return np.array([v.features for v in ev]), verifier.score(
        [e.question for e in examples], [v.text for v in ev]
    )


f_cal, v_cal = signals(g_cal, cal, l_cal, damping)
f_test, v_test = signals(g_test, test, l_test, damping)
f_thr, v_thr = signals(g_thr, thr, l_thr, damping)
n_rank = 4  # FEATURES[:4] are ranker probabilities, the rest come from the graph


def views_of(f, v):
    return {
        "Top ranker score": (f[:, :1], FEATURES[:1]),
        "All ranker scores": (f[:, :n_rank], FEATURES[:n_rank]),
        "Ranker + graph signals": (f, FEATURES),
        "Verifier": (v[:, None], ("verifier",)),
        "Verifier + ranker + graph": (np.c_[f, v], (*FEATURES, "verifier")),
    }


views, on_test, on_thr = views_of(f_cal, v_cal), views_of(f_test, v_test), views_of(f_thr, v_thr)
gate, probs = {}, {}
hops = np.array([e.hops for e in test])
for name, (xc, names) in views.items():
    xt = on_test[name][0]
    model = Calibrator.fit(names, xc, y_cal)
    p = probs[name] = model.predict(xt)
    # Threshold from its own split, so the test false-answer rate is a genuine check.
    p_cal = model.predict(xc)
    t = threshold_for(y_thr, model.predict(on_thr[name][0]), args.budget)
    pair = {}
    for e, value in zip(test, p, strict=True):
        pair.setdefault(e.qid, {})[e.answerable] = value
    gate[name] = {
        "calibration_auroc": auroc(y_cal, p_cal),  # for choosing between models
        "auroc": auroc(y, p),
        "ci": bootstrap(lambda i, p=p: auroc(y[i], p[i]), ids),
        "ece": ece(y, p),
        "pair_accuracy": np.mean(
            [(v[True] > v[False]) + 0.5 * (v[True] == v[False]) for v in pair.values()]
        ),
        "threshold": t,
        "false_answer_rate": (p[y == 0] >= t).mean(),
        "answered_when_answerable": (p[y == 1] >= t).mean(),
        "auroc_by_hops": {int(h): auroc(y[hops == h], p[hops == h]) for h in sorted(set(hops))},
    }
    if name == "Verifier + ranker + graph":
        model.save(RESULTS / "gate.json", threshold=t, damping=damping, budget=args.budget)

full, simple = probs["Verifier + ranker + graph"], probs["Top ranker score"]
differences["full gate minus top-score AUROC"] = [
    auroc(y, full) - auroc(y, simple),
    *bootstrap(lambda i: auroc(y[i], full[i]) - auroc(y[i], simple[i]), ids),
]
curves = {
    n: [v[:: max(1, len(y) // 100)].tolist() for v in risk_coverage(y, p)] for n, p in probs.items()
}
report = {
    "test_rows": len(test),
    "test_questions": len(set(ids)),
    "damping": damping,
    "damping_grid": grid,
    "retrieval": retrieval,
    "gate": gate,
    "differences": differences,
    "curves": curves,
}
(RESULTS / "metrics.json").write_text(json.dumps(report, indent=1, default=float))
np.savez(CACHE / "test_probs.npz", y=y, **{n.replace(" ", "_"): p for n, p in probs.items()})
print(
    json.dumps(
        {k: report[k] for k in ("retrieval", "gate", "differences")}, indent=1, default=float
    )
)
