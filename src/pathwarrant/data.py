"""MuSiQue-Full loading and leakage-safe splitting."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    idx: int
    title: str
    text: str
    is_supporting: bool = False


@dataclass(frozen=True)
class Example:
    qid: str
    question: str
    passages: tuple[Passage, ...]
    answers: tuple[str, ...]
    answerable: bool

    @property
    def hops(self) -> int:
        """Hop count, encoded by MuSiQue in the id prefix (2hop__, 3hop1__, ...)."""
        return int(self.qid[0])

    @property
    def gold(self) -> set[int]:
        return {p.idx for p in self.passages if p.is_supporting}


def parse(row: dict) -> Example:
    passages = tuple(
        Passage(p["idx"], p["title"], p["paragraph_text"], bool(p["is_supporting"]))
        for p in row["paragraphs"]
    )
    answers = (row["answer"], *row.get("answer_aliases", []))
    return Example(row["id"], row["question"], passages, answers, bool(row["answerable"]))


def read(path: Path) -> Iterator[Example]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield parse(json.loads(line))


def bucket(qid: str, salt: str) -> float:
    """Stable number in [0, 1) for a question id.

    An answerable question and its unanswerable twin share an id, so splitting on
    this value always keeps the pair on the same side.
    """
    return int(hashlib.sha256(f"{salt}:{qid}".encode()).hexdigest()[:8], 16) / 2**32
