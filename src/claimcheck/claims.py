"""Split an AI-written text into claims. The rules here are the ones written in docs/LABELS.md."""

from __future__ import annotations

import re

from .text import sentence_spans, words

_BULLET = re.compile(r"^\s*(?:[-*•‣–]|\d{1,2}[.)])\s+")
_CHATTER = re.compile(
    r"^(?:sure|certainly|of course|okay|ok|here(?:'s| is| are)\b.*(?:summary|overview|answer|article|response)"
    r"|i hope|let me know|note that this|unable to answer|i(?:'m| am) (?:sorry|unable)|i can(?:not|'t))\b",
    re.IGNORECASE,
)


def is_claim(sentence: str) -> bool:
    """A claim says something checkable. Headings, questions, chatter and refusals do not."""
    body = _BULLET.sub("", sentence).strip().strip("*#_ ")
    if len(words(body)) < 4 or body.endswith((":", "?")):
        return False
    return not _CHATTER.match(body)


def claim_spans(text: str) -> list[tuple[int, int]]:
    """Offsets of each claim, with any bullet or list marker left out."""
    spans = []
    for start, end in sentence_spans(text):
        if not is_claim(text[start:end]):
            continue
        marker = _BULLET.match(text[start:end])
        spans.append((start + (marker.end() if marker else 0), end))
    return spans
