"""Turn passage scores into a short, connected evidence path."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .graph import EvidenceGraph, mentions
from .lexical import tokens

_COMMON = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "at",
    "to",
    "is",
    "was",
    "were",
    "are",
    "be",
    "by",
    "for",
    "from",
    "with",
    "and",
    "or",
    "which",
    "who",
    "whom",
    "what",
    "when",
    "where",
    "how",
    "many",
    "much",
    "did",
    "does",
    "do",
    "that",
    "this",
    "it",
    "its",
    "as",
}


def sigmoid(x) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(x, float)))


@dataclass(frozen=True)
class Evidence:
    order: tuple[int, ...]  # passage positions, best first
    text: str  # compressed text the verifier reads
    snippets: tuple[str, ...]
    features: tuple[float, ...]


FEATURES = ("top1", "top2", "top3", "top4", "graph_mass", "connected", "entity_coverage")


def rank(graph: EvidenceGraph, question: str, logits: np.ndarray, damping: float) -> np.ndarray:
    """damping=0 is the ranker alone; higher values trust graph neighbours more."""
    prior = sigmoid(logits)
    return prior if damping == 0 else graph.pagerank(question, prior, damping)


def compress(text: str, wanted: set[str], keep: int = 2) -> str:
    """Keep the `keep` sentences that share most words with `wanted`, in original order."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    overlap = [len(wanted & set(tokens(s))) for s in sentences]
    best = sorted(range(len(sentences)), key=lambda i: (-overlap[i], i))[:keep]
    return " ".join(sentences[i] for i in sorted(best))


def wanted_words(graph: EvidenceGraph, question: str, order: Sequence[int]) -> set[str]:
    """Words worth keeping: those in the question, plus entities that link path passages."""
    links = {
        w for i in order for j in order if i < j for e in graph.links(i, j)[:5] for w in e.split()
    }
    return (set(tokens(question)) | links) - _COMMON


def select(
    graph: EvidenceGraph, question: str, logits: np.ndarray, damping: float, k: int = 4
) -> Evidence:
    scores = rank(graph, question, logits, damping)
    order = [int(i) for i in np.argsort(-scores, kind="stable")[:k]]
    wanted = wanted_words(graph, question, order)
    snippets = tuple(compress(graph.passages[i].text, wanted) for i in order)
    text = " ".join(
        f"[{n}] {graph.passages[i].title}: {s}"
        for n, (i, s) in enumerate(zip(order, snippets), start=1)
    )
    probs = np.sort(sigmoid(logits))[::-1][:4]
    probs = np.pad(probs, (0, 4 - len(probs)))
    joined = [any(graph.links(i, j) for j in order if j != i) for i in order]
    asked = mentions(question)
    covered = [any(e in graph.by_entity and i in graph.by_entity[e] for i in order) for e in asked]
    features = (
        *map(float, probs),
        float(scores[order].sum() / scores.sum()),
        float(np.mean(joined)),
        float(np.mean(covered)) if covered else 0.0,
    )
    return Evidence(tuple(order), text, snippets, features)


def passage_texts(passages: Sequence) -> list[str]:
    return [f"{p.title}. {p.text}" for p in passages]
