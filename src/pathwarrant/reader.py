"""Extractive reader over the whole evidence path."""

import re
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from .data import Passage
from .evidence import compress, wanted_words
from .graph import EvidenceGraph
from .scorer import DEVICE

BASE = "deepset/minilm-uncased-squad2"


def context(
    graph: EvidenceGraph, question: str, order: Sequence[int], keep: int = 3
) -> tuple[str, list[int]]:
    """Join the path into one text, with the character offset where each passage starts.

    Reading passages together is what lets the model use one to interpret the next.
    """
    wanted = wanted_words(graph, question, order)
    text, starts = "", []
    for i in order:
        p: Passage = graph.passages[i]
        starts.append(len(text))
        text += f"{p.title}: {compress(p.text, wanted, keep)} "
    return text.strip(), starts


def find_answers(text: str, answers: Sequence[str]) -> list[tuple[int, int]]:
    """Character spans of every occurrence of any accepted answer."""
    spans = set()
    for a in answers:
        if a.strip():
            pattern = rf"(?<!\w){re.escape(a.strip())}(?!\w)"
            spans |= {m.span() for m in re.finditer(pattern, text, re.IGNORECASE)}
    return sorted(spans)


class Reader:
    """Copies a span from the evidence. It cannot produce text that is not there."""

    def __init__(self, path: str | Path = BASE, max_length: int = 384):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForQuestionAnswering.from_pretrained(path).to(DEVICE).eval()
        self.max_length = max_length

    def _encode(self, questions: Sequence[str], texts: Sequence[str]):
        enc = self.tokenizer(
            list(questions),
            list(texts),
            truncation="only_second",
            max_length=self.max_length,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")
        inside = torch.tensor([[s == 1 for s in enc.sequence_ids(n)] for n in range(len(texts))])
        return enc.to(DEVICE), offsets.to(DEVICE), inside.to(DEVICE)

    @torch.inference_mode()
    def read(self, question: str, text: str, max_tokens: int = 24) -> tuple[str, int]:
        """Best span and its character offset."""
        self.model.eval()
        enc, offsets, inside = self._encode([question], [text])
        out = self.model(**enc)
        start = out.start_logits[0].masked_fill(~inside[0], -1e9)
        end = out.end_logits[0].masked_fill(~inside[0], -1e9)
        pairs = start[:, None] + end[None, :]
        band = torch.ones_like(pairs, dtype=torch.bool).triu().tril(max_tokens)
        i, j = divmod(int(pairs.masked_fill(~band, -1e9).argmax()), pairs.shape[1])
        first, last = int(offsets[0, i, 0]), int(offsets[0, j, 1])
        return text[first:last], first

    def fit(self, questions, texts, spans, epochs=2, batch_size=16, micro_batch=4, lr=4e-5, seed=0):
        """Maximise the total probability of all answer occurrences (start and end)."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.model.base_model.embeddings.requires_grad_(False)
        weights = [p for p in self.model.parameters() if p.requires_grad]
        optimiser = torch.optim.AdamW(weights, lr=lr, weight_decay=0.01)
        total = epochs * -(-len(texts) // batch_size)
        warm = max(1, total // 10)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimiser, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm)))
        )
        self.model.train()
        step, recent, history, began = 0, [], [], time.time()
        for _ in range(epochs):
            order = rng.permutation(len(texts))
            for at in range(0, len(order), batch_size):
                ix = sorted(order[at : at + batch_size], key=lambda i: len(texts[i]))
                batch_loss = 0.0
                for m in range(0, len(ix), micro_batch):
                    part = ix[m : m + micro_batch]
                    enc, offsets, inside = self._encode(
                        [questions[i] for i in part], [texts[i] for i in part]
                    )
                    starts, ends = torch.zeros_like(inside), torch.zeros_like(inside)
                    for n, i in enumerate(part):
                        for a, b in spans[i]:
                            s = (
                                (offsets[n, :, 0] <= a) & (offsets[n, :, 1] > a) & inside[n]
                            ).nonzero()
                            t = (
                                (offsets[n, :, 0] < b) & (offsets[n, :, 1] >= b) & inside[n]
                            ).nonzero()
                            if len(s) and len(t):
                                starts[n, s[0, 0]] = ends[n, t[0, 0]] = True
                    usable = starts.any(1)  # false only if truncation removed every answer
                    if not usable.any():
                        continue
                    out = self.model(**enc)
                    loss = 0.0
                    for logits, gold in ((out.start_logits, starts), (out.end_logits, ends)):
                        logp = logits.masked_fill(~inside, -1e9).log_softmax(-1)
                        marginal = logp.masked_fill(~gold, -1e9).logsumexp(-1)
                        loss = loss - marginal[usable].sum() / (2 * len(ix))
                    loss.backward()
                    batch_loss += loss.item()
                torch.nn.utils.clip_grad_norm_(weights, 1.0)
                optimiser.step()
                schedule.step()
                optimiser.zero_grad()
                step += 1
                recent.append(batch_loss)
                if step % 25 == 0 or step == total:
                    history.append((step, float(np.mean(recent))))
                    rate = step / (time.time() - began)
                    print(
                        f"step {step}/{total} loss {history[-1][1]:.4f} {rate:.2f} it/s", flush=True
                    )
                    recent = []
        return history

    def save(self, path: str | Path) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
