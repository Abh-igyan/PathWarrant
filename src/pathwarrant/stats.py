"""Selective-prediction metrics and paired bootstrap intervals."""

import re
import string
from collections.abc import Callable, Sequence

import numpy as np


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Probability a random positive outranks a random negative; ties count half."""
    y, s = np.asarray(labels, bool), np.asarray(scores, float)
    pos, neg = y.sum(), (~y).sum()
    if not pos or not neg:
        return float("nan")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def risk_coverage(correct: Sequence[int], confidence: Sequence[float]):
    """Error rate among answered questions as coverage grows, most confident first."""
    order = np.argsort(-np.asarray(confidence, float), kind="stable")
    wrong = 1 - np.asarray(correct, float)[order]
    n = np.arange(1, len(wrong) + 1)
    return n / len(wrong), np.cumsum(wrong) / n


def ece(labels: Sequence[int], probs: Sequence[float], bins: int = 10) -> float:
    y, p = np.asarray(labels, float), np.asarray(probs, float)
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(
        sum(
            (which == b).mean() * abs(y[which == b].mean() - p[which == b].mean())
            for b in range(bins)
            if (which == b).any()
        )
    )


def bootstrap(
    statistic: Callable[[np.ndarray], float], groups: Sequence[str], n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% interval, resampling whole question groups.

    Twins share an id and are not independent, so resampling rows would make the
    interval too narrow. `statistic` receives the row indices of each resample.
    """
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    values = [
        statistic(np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]))
        for _ in range(n)
    ]
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def normalise_answer(text: str) -> str:
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_match(prediction: str, answers: Sequence[str]) -> bool:
    return normalise_answer(prediction) in {normalise_answer(a) for a in answers}
