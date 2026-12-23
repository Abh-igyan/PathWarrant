"""Question-level splits. Threshold and test come from MuSiQue's own dev file."""

from collections import defaultdict
from pathlib import Path

from .data import Example, bucket, read

TRAIN = Path("data/raw/train.jsonl")
DEV = Path("data/raw/dev.jsonl")
# Disjoint id ranges: the verifier must learn from ranker scores on questions the
# ranker never saw, otherwise it learns to trust scores that are too good.
RANGES = {
    "ranker": (TRAIN, 0.00, 0.32),
    "verifier": (TRAIN, 0.32, 0.66),
    "calibration": (TRAIN, 0.66, 0.77),
    # The threshold is set on dev questions, which are distributed like the test
    # ones. One chosen on train questions let far more wrong answers through.
    "threshold": (DEV, 0.00, 0.26),
    "test": (DEV, 0.26, 1.00),
}


def load(split: str, limit: int | None = None) -> list[Example]:
    path, low, high = RANGES[split]
    groups: dict[str, list[Example]] = defaultdict(list)
    for e in read(path):
        if low <= bucket(e.qid, "pathwarrant") < high:
            groups[e.qid].append(e)
    return [e for qid in sorted(groups)[:limit] for e in groups[qid]]
