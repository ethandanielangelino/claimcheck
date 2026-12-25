"""Scores with honest uncertainty.

Balanced accuracy = the average of "how often it is right on supported claims" and "how often it
is right on unsupported ones". Always answering "supported" gets 50%, however lopsided the data.

The 95% range comes from re-drawing whole *documents* 2,000 times (a cluster bootstrap). Claims
from one document tend to succeed or fail together, so re-drawing single claims would make the
range look narrower than it really is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .schema import LABELS, SUPPORTED

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
REPEATS = 2000


@dataclass(frozen=True)
class Range:
    value: float
    low: float
    high: float

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in vars(self).items()}


def per_doc_confusion(gold: Ints, pred: Ints, docs: list[str], k: int) -> Floats:
    """Array [document, true label, predicted label] of counts."""
    _, doc_index = np.unique(np.asarray(docs), return_inverse=True)
    table = np.zeros((doc_index.max() + 1, k, k))
    np.add.at(table, (doc_index, gold, pred), 1)
    return table


def _balanced(confusion: Floats) -> Floats:
    """Balanced accuracy for each [..., true, predicted] table; ignores labels that never occur."""
    totals = confusion.sum(-1)
    right = np.diagonal(confusion, axis1=-2, axis2=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(totals > 0, right / totals, np.nan)
    return np.nanmean(recall, axis=-1)


def bootstrap_draws(per_doc: Floats, repeats: int = REPEATS, seed: int = 0) -> Floats:
    """Balanced accuracy in each re-drawn data set. Same seed + same documents = paired draws."""
    rng = np.random.default_rng(seed)
    n = len(per_doc)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=repeats).astype(float)
    k = per_doc.shape[1]
    return _balanced((weights @ per_doc.reshape(n, -1)).reshape(repeats, k, k))


def balanced_accuracy(gold: Ints, pred: Ints, docs: list[str], k: int) -> tuple[Range, Floats]:
    per_doc = per_doc_confusion(gold, pred, docs, k)
    draws = bootstrap_draws(per_doc)
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return Range(float(_balanced(per_doc.sum(0))), float(low), float(high)), draws


def binary(labels: list[str]) -> Ints:
    return np.array([int(x == SUPPORTED) for x in labels], dtype=np.int64)


def three_way(labels: list[str]) -> Ints:
    return np.array([LABELS.index(x) for x in labels], dtype=np.int64)


def best_threshold(sets: list[tuple[Ints, Floats]]) -> tuple[float, float]:
    """The cut-off with the best balanced accuracy, averaged so every data set counts equally."""
    grid = np.linspace(0.01, 0.99, 99)
    scores = np.zeros_like(grid)
    for gold, p in sets:
        pos, neg = np.sort(p[gold == 1]), np.sort(p[gold == 0])
        caught = 1 - np.searchsorted(pos, grid, side="left") / len(pos)
        rejected = np.searchsorted(neg, grid, side="left") / len(neg)
        scores += (caught + rejected) / 2
    scores /= len(sets)
    best = np.flatnonzero(scores >= scores.max() - 1e-12)
    pick = int(best[len(best) // 2])  # middle of a tie, not an edge
    return float(round(grid[pick], 2)), float(scores[pick])


def calibration_bins(correct: Floats, confidence: Floats, bins: int = 10) -> list[dict[str, float]]:
    """Group by stated confidence and compare it with how often the answer was right."""
    order = np.argsort(confidence)
    return [
        {
            "confidence": round(float(confidence[part].mean()), 4),
            "accuracy": round(float(correct[part].mean()), 4),
            "n": len(part),
        }
        for part in np.array_split(order, bins)
        if len(part)
    ]


def calibration_error(correct: Floats, confidence: Floats, bins: int = 10) -> float:
    rows = calibration_bins(correct, confidence, bins)
    total = sum(r["n"] for r in rows)
    return float(sum(r["n"] * abs(r["confidence"] - r["accuracy"]) for r in rows) / total)
