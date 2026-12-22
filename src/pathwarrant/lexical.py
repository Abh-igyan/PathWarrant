"""BM25 over one question's candidate passages."""

import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25(question: str, texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    docs = [Counter(tokens(t)) for t in texts]
    lengths = np.array([sum(d.values()) for d in docs], float)
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    scores = np.zeros(len(docs))
    for term in set(tokens(question)):
        tf = np.array([d[term] for d in docs], float)
        df = (tf > 0).sum()
        if df:
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            scores += idf * tf * (k1 + 1) / (tf + norm)
    return scores
