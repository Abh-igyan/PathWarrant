"""Question + passages -> evidence path -> answer or abstain."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .calibration import Calibrator
from .data import Passage
from .evidence import passage_texts, select, sigmoid
from .graph import EvidenceGraph
from .reader import Reader, context
from .scorer import Scorer


@dataclass
class Result:
    answered: bool
    confidence: float
    threshold: float
    candidate: str
    source: int
    path: list[dict]
    edges: list[dict]
    scores: list[float]


class PathWarrant:
    def __init__(self, root: Path = Path(".")):
        self.ranker = Scorer(root / "models/ranker", max_length=160)
        self.verifier = Scorer(root / "models/verifier", max_length=None)
        self.gate, extra = Calibrator.load(root / "results/gate.json")
        self.threshold, self.damping = extra["threshold"], extra["damping"]
        self.reader = Reader(root / "models/reader")

    def ask(
        self, question: str, passages: Sequence[Passage], threshold: float | None = None
    ) -> Result:
        threshold = self.threshold if threshold is None else threshold
        logits = self.ranker.score([question] * len(passages), passage_texts(passages))
        graph = EvidenceGraph(passages)
        ev = select(graph, question, logits, self.damping)
        verdict = self.verifier.score([question], [ev.text])
        confidence = float(self.gate.predict([*ev.features, *verdict])[0])
        text, starts = context(graph, question, ev.order)
        span, offset = self.reader.read(question, text)
        where = bisect_right(starts, offset) - 1
        path = [
            {"idx": passages[i].idx, "title": passages[i].title, "snippet": s}
            for i, s in zip(ev.order, ev.snippets, strict=True)
        ]
        edges = [
            {"a": passages[i].idx, "b": passages[j].idx, "via": graph.links(i, j)[:3]}
            for n, i in enumerate(ev.order)
            for j in ev.order[n + 1 :]
            if graph.links(i, j)
        ]
        return Result(
            answered=confidence >= threshold,
            confidence=confidence,
            threshold=threshold,
            candidate=span,
            source=passages[ev.order[where]].idx,
            path=path,
            edges=edges,
            scores=[round(float(s), 4) for s in sigmoid(logits)],
        )
