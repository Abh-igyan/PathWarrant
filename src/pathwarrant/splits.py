"""Question-level splits. The test split comes from MuSiQue's own dev file."""

from collections import defaultdict
from pathlib import Path

from .data import Example, bucket, read

TRAIN = Path("data/raw/train_sample.jsonl")
DEV = Path("data/raw/dev.jsonl")
# Disjoint id ranges: the verifier must learn from ranker scores on questions the
# ranker never saw, otherwise it learns to trust scores that are too good.
RANGES = {
    "ranker": (TRAIN, 0.00, 0.32),
    "verifier": (TRAIN, 0.32, 0.66),
    "calibration": (TRAIN, 0.66, 0.77),
    "test": (DEV, 0.00, 0.26),
}


def load(split: str, limit: int | None = None) -> list[Example]:
    path, low, high = RANGES[split]
    groups: dict[str, list[Example]] = defaultdict(list)
    for e in read(path):
        if low <= bucket(e.qid, "pathwarrant") < high:
            groups[e.qid].append(e)
    return [e for qid in sorted(groups)[:limit] for e in groups[qid]]
