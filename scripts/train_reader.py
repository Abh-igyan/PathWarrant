"""Fine-tune the reader on joined evidence paths, then compare it on calibration."""

import argparse
import json
from pathlib import Path

import numpy as np

from pathwarrant.evidence import passage_texts, select
from pathwarrant.graph import EvidenceGraph
from pathwarrant.lexical import bm25
from pathwarrant.reader import Reader, context, find_answers
from pathwarrant.splits import load
from pathwarrant.stats import exact_match

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int)
parser.add_argument("--out", type=Path, default=Path("models/reader"))
args = parser.parse_args()
damping = json.loads(Path("results/gate.json").read_text())["damping"]


def cached(split):
    return [np.array(r) for r in json.loads(Path(f"data/cache/ranker_{split}.json").read_text())]


def paths(split):
    """Retrieved evidence, as at test time, for the answerable questions of a split."""
    for e, s in zip(load(split, args.limit), cached(split), strict=True):
        if e.answerable:
            g = EvidenceGraph(e.passages)
            yield e, context(g, e.question, select(g, e.question, s, damping).order)[0]


q, t, spans, seen = [], [], [], 0
rng = np.random.default_rng(0)
sources = list(paths("verifier"))
for e in load("ranker"):
    # The ranker trained on these, so its scores would be unrealistically good.
    # Use gold passages plus hard negatives from the untrained retriever instead.
    if e.answerable:
        g = EvidenceGraph(e.passages)
        hard = np.argsort(-g.pagerank(e.question, bm25(e.question, passage_texts(e.passages))))
        gold = [i for i, p in enumerate(e.passages) if p.is_supporting]
        order = gold + [int(i) for i in hard if i not in gold][: 4 - len(gold)]
        sources.append((e, context(g, e.question, list(rng.permutation(order)))[0]))
for e, text in sources:
    seen += 1
    found = find_answers(text, e.answers)
    if found:
        q.append(e.question)
        t.append(text)
        spans.append(found)
print(f"{len(t)} training rows; answer text present in {len(t) / seen:.2f} of {seen}", flush=True)
q, t, spans = q[: args.limit], t[: args.limit], spans[: args.limit]

cal = list(paths("calibration"))
cal = [cal[i] for i in np.random.default_rng(3).choice(len(cal), args.limit or 200, replace=False)]


def accuracy(reader):
    return float(np.mean([exact_match(reader.read(e.question, x)[0], e.answers) for e, x in cal]))


reader = Reader()
before = accuracy(reader)
ceiling = float(np.mean([bool(find_answers(x, e.answers)) for e, x in cal]))
print(f"calibration exact match before {before:.3f}, ceiling {ceiling:.3f}", flush=True)
history = reader.fit(q, t, spans)
reader.save(args.out)
after = accuracy(reader)
print(f"calibration exact match after {after:.3f}", flush=True)
if not args.limit:
    out = {"before": before, "after": after, "ceiling": ceiling, "n": len(cal), "loss": history}
    Path("results/reader_calibration.json").write_text(json.dumps(out, indent=1))
