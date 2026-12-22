"""Measure what this machine can train and score, to size the experiments."""

import itertools
import time

from pathwarrant.data import read
from pathwarrant.scorer import Scorer

pairs = [
    (e.question, f"{p.title}. {p.text}")
    for e in itertools.islice(read("data/raw/train_sample.jsonl"), 12)
    for p in e.passages
]
q, t = map(list, zip(*pairs))
for length in (160, 256):
    s = Scorer(max_length=length)
    texts = t if length == 160 else [" ".join(t[i : i + 2]) for i in range(len(t))]
    began = time.time()
    s.score(q[:96], texts[:96])
    print(f"len {length}: score {96 / (time.time() - began):.1f} pairs/s", flush=True)
    began = time.time()
    s.fit(q[:64], texts[:64], [0.0, 1.0] * 32, log_every=99)
    print(f"len {length}: train {64 / (time.time() - began):.1f} pairs/s", flush=True)
