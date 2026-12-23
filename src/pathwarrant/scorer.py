"""A small cross-encoder that reads (question, text) and returns one logit."""

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Scorer:
    def __init__(self, path: str | Path = BASE, max_length: int | None = 192):
        """max_length=None uses the length saved with the model (256 if none was)."""
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1)
        # float(): some checkpoints are stored in half precision, which breaks training.
        self.model.float().to(DEVICE)
        self.max_length = max_length or getattr(self.model.config, "pw_max_length", 256)

    def _encode(self, questions: Sequence[str], texts: Sequence[str]):
        return self.tokenizer(
            list(questions),
            list(texts),
            truncation="only_second",
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(DEVICE)

    @torch.inference_mode()
    def score(
        self, questions: Sequence[str], texts: Sequence[str], batch_size: int = 32
    ) -> np.ndarray:
        """Logits in input order. Batches are length-sorted to avoid wasted padding."""
        self.model.eval()
        order = np.argsort([len(t) for t in texts], kind="stable")
        out = np.zeros(len(texts))
        for start in range(0, len(order), batch_size):
            ix = order[start : start + batch_size]
            batch = self._encode([questions[i] for i in ix], [texts[i] for i in ix])
            out[ix] = self.model(**batch).logits.squeeze(-1).cpu().numpy()
        return out

    def fit(
        self,
        questions: Sequence[str],
        texts: Sequence[str],
        labels: Sequence[float],
        epochs: int = 1,
        batch_size: int = 16,
        micro_batch: int = 8,
        lr: float = 3e-5,
        seed: int = 0,
        log_every: int = 50,
    ) -> list[tuple[int, float]]:
        """Binary cross-entropy with AdamW, linear warm-up then linear decay.

        Word embeddings stay frozen (about half the weights) and each batch is split
        into length-sorted micro-batches, so training fits in roughly 1 GB of RAM.
        """
        self.model.base_model.embeddings.requires_grad_(False)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        optimiser = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
        )
        total = epochs * -(-len(texts) // batch_size)
        warm = max(1, total // 10)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimiser, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm)))
        )
        loss_fn = torch.nn.BCEWithLogitsLoss()
        history, recent, step, began = [], [], 0, time.time()
        self.model.train()
        for _ in range(epochs):
            order = rng.permutation(len(texts))
            for start in range(0, len(order), batch_size):
                ix = order[start : start + batch_size]
                ix = sorted(ix, key=lambda i: len(texts[i]))
                batch_loss = 0.0
                for m in range(0, len(ix), micro_batch):
                    part = ix[m : m + micro_batch]
                    batch = self._encode([questions[i] for i in part], [texts[i] for i in part])
                    target = torch.tensor(
                        [labels[i] for i in part], dtype=torch.float32, device=DEVICE
                    )
                    # Weight by size so the gradient equals that of the full batch.
                    loss = loss_fn(self.model(**batch).logits.squeeze(-1), target)
                    loss = loss * len(part) / len(ix)
                    loss.backward()
                    batch_loss += loss.item()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimiser.step()
                schedule.step()
                optimiser.zero_grad()
                step += 1
                recent.append(batch_loss)
                if step % log_every == 0 or step == total:
                    history.append((step, float(np.mean(recent))))
                    rate = step / (time.time() - began)
                    print(
                        f"step {step}/{total} loss {history[-1][1]:.4f} {rate:.2f} it/s", flush=True
                    )
                    recent = []
        return history

    def save(self, path: str | Path) -> None:
        self.model.config.pw_max_length = self.max_length
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
