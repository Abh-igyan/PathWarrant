"""Small logistic models that turn raw signals into a probability of 'answerable'."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .evidence import sigmoid


@dataclass
class Calibrator:
    names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float

    @classmethod
    def fit(cls, names, x, y, l2: float = 1.0) -> "Calibrator":
        """L2-regularised logistic regression by Newton's method."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        mean, scale = x.mean(0), np.maximum(x.std(0), 1e-9)
        z = np.c_[(x - mean) / scale, np.ones(len(x))]
        penalty = np.diag([l2] * x.shape[1] + [0.0])
        w = np.zeros(z.shape[1])
        for _ in range(50):
            p = sigmoid(z @ w)
            hessian = (z * (p * (1 - p))[:, None]).T @ z + penalty
            step = np.linalg.solve(hessian, z.T @ (p - y) + penalty @ w)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        return cls(tuple(names), mean, scale, w[:-1], float(w[-1]))

    def predict(self, x) -> np.ndarray:
        z = (np.atleast_2d(np.asarray(x, float)) - self.mean) / self.scale
        return sigmoid(z @ self.weights + self.bias)

    def save(self, path: Path, **extra) -> None:
        body = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in vars(self).items()}
        path.write_text(json.dumps({**body, **extra}, indent=2))

    @classmethod
    def load(cls, path: Path) -> tuple["Calibrator", dict]:
        body = json.loads(path.read_text())
        own = [body.pop(k) for k in ("names", "mean", "scale", "weights", "bias")]
        return cls(tuple(own[0]), *map(np.array, own[1:4]), own[4]), body


def threshold_for(y, p, max_false_answer: float) -> float:
    """Lowest threshold whose false-answer rate on unanswerable rows is within budget."""
    y, p = np.asarray(y, bool), np.asarray(p, float)
    negatives = np.sort(p[~y])[::-1]
    allowed = int(np.floor(max_false_answer * len(negatives)))
    if allowed >= len(negatives):
        return 0.0
    return float(np.nextafter(negatives[allowed], 2.0))
