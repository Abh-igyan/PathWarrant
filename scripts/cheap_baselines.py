"""Twin overlap, and support recall before any neural model (training ids only)."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from pathwarrant.data import bucket, read
from pathwarrant.graph import EvidenceGraph
from pathwarrant.lexical import bm25

groups = defaultdict(list)
for e in read(Path("data/raw/train_sample.jsonl")):
    if bucket(e.qid, "peek") < 0.12:
        groups[e.qid].append(e)
uniq = [len({p.text for e in g for p in e.passages}) for g in groups.values()]
print("ids", len(uniq), "unique passages per twin pair", np.mean(uniq))
rec = defaultdict(list)
for g in groups.values():
    for e in (x for x in g if x.answerable):
        texts = [f"{p.title}. {p.text}" for p in e.passages]
        lex = bm25(e.question, texts)
        graph = EvidenceGraph(e.passages)
        gold = [i for i, p in enumerate(e.passages) if p.is_supporting]
        runs = {"bm25": lex}
        for d in (0.3, 0.5, 0.7):
            runs[f"graph d={d}"] = graph.pagerank(e.question, lex, damping=d)
        for name, s in runs.items():
            top = np.argsort(-s)
            for k in (3, 5):
                rec[name, k].append(np.mean([i in top[:k] for i in gold]))
        rec["gold passages connected", 0].append(
            np.mean([any(graph.links(i, j) for j in gold if j != i) for i in gold])
        )
for key, v in rec.items():
    print(key, round(float(np.mean(v)), 3))
