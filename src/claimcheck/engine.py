"""Check a whole AI-written text: split into claims, label each, and point to the evidence."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .cascade import sureness
from .claims import claim_spans
from .methods import Method
from .schema import CONTRADICTED, NOT_FOUND, SUPPORTED, UNSUPPORTED, Example, Prediction
from .text import overlap, sentence_spans

EVIDENCE_CANDIDATES = 5


@dataclass(frozen=True)
class Checked:
    start: int
    end: int
    claim: str
    label: str
    confidence: float
    evidence_start: int | None
    evidence_end: int | None
    checked_by: str


def _confidence(p: Prediction, label: str) -> float:
    """The model's own probability for the label it gave."""
    if label == SUPPORTED:
        return p.p_supported
    if p.p_contradicted is None:
        return 1 - p.p_supported
    if label == CONTRADICTED:
        return p.p_contradicted
    return max(0.0, 1 - p.p_supported - p.p_contradicted)


def _example(source: str, claim: str) -> Example:
    return Example("", "visitor", "", source, claim, "")


def check(
    source: str,
    text: str,
    small: Method,
    threshold: float,
    dial: float = 0.0,
    ask_large: Callable[[str, str], Prediction | None] | None = None,
    max_claims: int = 40,
) -> list[Checked]:
    """`ask_large` may return None (no budget, error); the small model's answer then stands."""
    spans = claim_spans(text)[:max_claims]
    if not spans:
        return []
    claims = [text[a:b] for a, b in spans]
    first = small.predict([_example(source, c) for c in claims])

    places = sentence_spans(source)
    pairs: list[tuple[int, tuple[int, int]]] = []
    for i, claim in enumerate(claims):
        near = sorted(places, key=lambda s: -overlap(claim, source[s[0] : s[1]]))
        pairs += [(i, s) for s in near[:EVIDENCE_CANDIDATES]]
    scored = small.predict([_example(source[a:b], claims[i]) for i, (a, b) in pairs])

    out = []
    for i, (claim, p) in enumerate(zip(claims, first, strict=True)):
        by, cut = small.name, threshold
        if ask_large and dial > 0 and sureness_of(p, threshold) <= dial:
            better = ask_large(source, claim)
            if better is not None:
                p, by, cut = better, "large model", 0.5
        label = p.label(cut)
        if label == UNSUPPORTED:
            label = NOT_FOUND
        options = [(s, q) for (j, s), q in zip(pairs, scored, strict=True) if j == i]
        best = None
        if options and label == CONTRADICTED:
            best = max(options, key=lambda o: o[1].p_contradicted or 0)[0]
        elif options and label == SUPPORTED:
            best = max(options, key=lambda o: o[1].p_supported)[0]
        elif options and overlap(claim, source[options[0][0][0] : options[0][0][1]]) >= 0.3:
            best = options[0][0]  # the closest sentence, so a reader can judge for themselves
        out.append(
            Checked(
                *spans[i], claim, label, round(_confidence(p, label), 3),
                best[0] if best else None, best[1] if best else None, by,
            )
        )  # fmt: skip
    return out


def sureness_of(p: Prediction, threshold: float) -> float:
    import numpy as np

    return float(sureness(np.array([p.p_supported]), threshold)[0])


def to_json(rows: list[Checked]) -> list[dict[str, Any]]:
    return [vars(r) for r in rows]
