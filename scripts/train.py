"""Train ranker and verifier, caching each stage. Safe to stop and rerun."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pathwarrant.evidence import passage_texts, select
from pathwarrant.graph import EvidenceGraph
from pathwarrant.lexical import bm25
from pathwarrant.scorer import BASE, Scorer
from pathwarrant.splits import load

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, help="ids per split, for a smoke test")
parser.add_argument("--out", type=Path, default=Path("."))
parser.add_argument("--verifier-base", default="microsoft/deberta-v3-base")
parser.add_argument("--verifier-length", type=int, default=384)
parser.add_argument("--verifier-lr", type=float, default=2e-5)
args = parser.parse_args()
MODELS, CACHE = args.out / "models", args.out / "data/cache"
CACHE.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
DAMPING = 0.5  # used to build verifier training inputs; the final value is set on calibration


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def score_split(name: str, split: str, scorer: Scorer) -> list[np.ndarray]:
    """Ranker logits per example; text shared by twins is scored once."""
    path = CACHE / f"{name}_{split}.json"
    if path.exists():
        return [np.array(x) for x in json.loads(path.read_text())]
    index: dict[tuple[str, str], int] = {}
    rows = []
    for e in load(split, args.limit):
        rows.append(
            [index.setdefault((e.question, t), len(index)) for t in passage_texts(e.passages)]
        )
    log(f"scoring {split} with {name}: {len(index)} unique pairs")
    logits = scorer.score([q for q, _ in index], [t for _, t in index])
    out = [logits[r] for r in rows]
    path.write_text(json.dumps([[round(float(v), 5) for v in r] for r in out]))
    return out


if not (MODELS / "ranker/config.json").exists():
    rng = np.random.default_rng(0)
    q, t, y = [], [], []
    for e in load("ranker", args.limit):
        if not e.answerable:
            continue
        texts = passage_texts(e.passages)
        hard = EvidenceGraph(e.passages).pagerank(e.question, bm25(e.question, texts))
        negatives = [i for i in np.argsort(-hard) if not e.passages[i].is_supporting]
        # Two hard negatives the cheap retriever likes, plus one random one.
        chosen = [*negatives[:2], rng.choice(negatives[2:])]
        positives = [i for i, p in enumerate(e.passages) if p.is_supporting]
        for i in (*positives, *chosen):
            q.append(e.question)
            t.append(texts[i])
            y.append(float(e.passages[i].is_supporting))
    log(f"training ranker on {len(y)} pairs, {np.mean(y):.2f} positive")
    ranker = Scorer(BASE, max_length=160)
    history = ranker.fit(q, t, y)
    ranker.save(MODELS / "ranker")
    (CACHE / "ranker_history.json").write_text(json.dumps(history))

ranker = Scorer(MODELS / "ranker", max_length=160)
train_logits = score_split("ranker", "verifier", ranker)

if not (MODELS / "verifier/config.json").exists():
    examples = load("verifier", args.limit)
    texts = [
        select(EvidenceGraph(e.passages), e.question, s, DAMPING).text
        for e, s in zip(examples, train_logits, strict=True)
    ]
    log(f"training verifier on {len(texts)} rows")
    verifier = Scorer(args.verifier_base, max_length=args.verifier_length)
    history = verifier.fit(
        [e.question for e in examples],
        texts,
        [float(e.answerable) for e in examples],
        epochs=2,
        lr=args.verifier_lr,
    )
    verifier.save(MODELS / "verifier")
    (CACHE / "verifier_history.json").write_text(json.dumps(history))
    del verifier

for split in ("calibration", "threshold", "test"):
    score_split("ranker", split, ranker)
del ranker
score_split("base", "test", Scorer(BASE, max_length=160))
log("done")
