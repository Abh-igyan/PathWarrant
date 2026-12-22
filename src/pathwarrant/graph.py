"""Passage-entity knowledge graph with personalised PageRank retrieval."""

import math
import re
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from .data import Passage

# A capitalised word, or an initial such as "J." when another capital follows. Other full
# stops end a span, so "Luke Bryan. It was" yields "Luke Bryan" and not one long name.
_WORD = r"(?:[A-Z]\.(?=\s?[A-Z])|[A-Z][\w'\u2019-]*)"
_SPAN = re.compile(rf"\b{_WORD}(?:\s+(?:of|the|de|la|and|von|van)(?=\s+[A-Z])|\s*{_WORD})*")
_POSSESSIVE = re.compile(r"['\u2019]s\b")
_STOP = {
    "the",
    "a",
    "an",
    "in",
    "on",
    "at",
    "it",
    "its",
    "he",
    "she",
    "they",
    "his",
    "her",
    "their",
    "this",
    "that",
    "these",
    "those",
    "as",
    "by",
    "for",
    "from",
    "with",
    "and",
    "but",
    "or",
    "if",
    "when",
    "while",
    "after",
    "before",
    "during",
    "who",
    "what",
    "which",
    "where",
    "how",
    "is",
    "was",
    "were",
    "are",
    "there",
    "however",
    "although",
    "since",
    "one",
    "two",
    "some",
    "many",
    "most",
    "both",
    "all",
}


def normalise(name: str) -> str:
    name = _POSSESSIVE.sub("", re.sub(r"\([^)]*\)", " ", name).lower())
    words = re.findall(r"\w+", name)
    while words and words[0] in _STOP:
        words.pop(0)
    return " ".join(words)


def mentions(text: str) -> set[str]:
    """Capitalised spans. Deliberately simple: no NER model, so every edge is explainable."""
    found = {normalise(m.group()) for m in _SPAN.finditer(text)}
    return {e for e in found if len(e) > 2 and e not in _STOP}


class EvidenceGraph:
    """Bipartite graph: passage nodes <-> entity nodes, weighted by entity rarity."""

    def __init__(self, passages: Sequence[Passage]):
        self.passages = list(passages)
        titles = {normalise(p.title) for p in self.passages} - {""}
        self.by_entity: dict[str, set[int]] = defaultdict(set)
        for i, p in enumerate(self.passages):
            own = mentions(p.text) | {normalise(p.title)}
            # A title mentioned anywhere in the text is a link, whatever its casing.
            words = re.findall(r"[^\W_]+", _POSSESSIVE.sub("", p.text.lower()))
            body = f" {' '.join(words)} "
            own |= {t for t in titles if len(t) > 3 and f" {t} " in body}
            for e in own - {""}:
                self.by_entity[e].add(i)
        self.entities = sorted(self.by_entity)
        self._eid = {e: j for j, e in enumerate(self.entities)}
        n, m = len(self.passages), len(self.entities)
        weights = np.zeros((n, m))
        for e, members in self.by_entity.items():
            for i in members:
                weights[i, self._eid[e]] = math.log(1 + n / len(members))
        self.weights = weights
        self._to_entity = weights / np.maximum(weights.sum(1, keepdims=True), 1e-12)
        self._to_passage = (weights / np.maximum(weights.sum(0, keepdims=True), 1e-12)).T

    def pagerank(
        self, question: str, prior: np.ndarray, damping: float = 0.5, steps: int = 20
    ) -> np.ndarray:
        """Passage scores after restarting at question entities and `prior` passages."""
        prior = np.clip(np.asarray(prior, float), 0, None)
        if prior.sum() == 0:
            prior = np.ones(len(self.passages))
        restart_p = prior / prior.sum()
        seeds = np.zeros(len(self.entities))
        for e in mentions(question):
            if e in self._eid:
                seeds[self._eid[e]] = 1.0
        if seeds.sum():
            restart_p, restart_e = restart_p / 2, seeds / seeds.sum() / 2
        else:
            restart_e = seeds
        p, ent = restart_p.copy(), restart_e.copy()
        for _ in range(steps):
            p, ent = (
                (1 - damping) * restart_p + damping * (ent @ self._to_passage),
                (1 - damping) * restart_e + damping * (p @ self._to_entity),
            )
        return p

    def links(self, i: int, j: int) -> list[str]:
        """Entities shared by two passages, rarest first."""
        shared = [e for e, members in self.by_entity.items() if i in members and j in members]
        return sorted(shared, key=lambda e: (len(self.by_entity[e]), e))
