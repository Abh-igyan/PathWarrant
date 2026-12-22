"""Print split sizes and the checks that matter for leakage."""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")
from pathwarrant.data import read

for name in ("train_sample", "dev"):
    n, hops, ids, words, sup, npass = 0, Counter(), Counter(), 0, Counter(), Counter()
    for ex in read(Path(f"data/raw/{name}.jsonl")):
        n += 1
        ids[ex.qid] += 1
        hops[ex.hops, ex.answerable] += 1
        sup[ex.hops, ex.answerable, len(ex.gold)] += 1
        npass[ex.answerable, len(ex.passages)] += 1
        words += sum(len(p.text.split()) for p in ex.passages) / len(ex.passages)
    print(name, n, "rows;", "rows per id", Counter(ids.values()))
    print("  hops/answerable", sorted(hops.items()))
    print("  hops/answerable/#supporting", sorted(sup.items()))
    print("  passages per question", npass.most_common(6), "mean words", round(words / n))
