"""Small, dependency-free text helpers: normalising, sentence splitting, chunking."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "no", "fig",
    "inc", "ltd", "co", "corp", "gen", "sen", "rep", "gov", "lt", "col", "sgt", "capt", "approx",
    "dept", "est", "al", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "u.s", "u.k", "u.n", "a.m", "p.m", "ph.d",
}  # fmt: skip

_BOUNDARY = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s+[\"'“‘(\[]?[A-Z0-9$£€])")
_WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")

_STOPWORDS = set(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "he",
        "she",
        "they",
        "them",
        "his",
        "her",
        "their",
        "we",
        "you",
        "i",
        "our",
        "your",
        "not",
        "no",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "will",
        "would",
        "can",
        "could",
        "may",
        "might",
        "should",
        "than",
        "then",
        "so",
        "such",
        "which",
        "who",
        "whom",
        "what",
        "when",
        "where",
        "how",
        "also",
        "into",
        "about",
        "over",
        "under",
        "after",
        "before",
        "between",
        "during",
        "more",
        "most",
    ]
)


def normalise(text: str) -> str:
    """Lower-case, strip accents and punctuation, collapse spaces. Used to spot duplicates."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    return re.sub(r"[\W_]+", " ", text).strip()


def doc_hash(text: str) -> str:
    return hashlib.sha1(normalise(text).encode()).hexdigest()[:16]


def _is_false_boundary(text: str, start: int, dot: int) -> bool:
    if text[dot] != ".":
        return False
    before = re.split(r"[\s(\[\"“]", text[start:dot])[-1]
    if before.lower().rstrip(".") in _ABBREVIATIONS:
        return True
    if len(before) == 1 and before.isupper():  # an initial, as in "J. Smith"
        return True
    # a list marker such as "1." at the start of a line
    return before.isdigit() and text[start:dot].strip() == before


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) offsets of sentences. New lines always end a sentence."""
    spans: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+", text):
        start, line_end = line.start(), line.end()
        for match in _BOUNDARY.finditer(text, line.start(), line.end()):
            if _is_false_boundary(text, start, match.start()):
                continue
            spans.append((start, match.end()))
            start = match.end()
        spans.append((start, line_end))
    trimmed = []
    for start, end in spans:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            trimmed.append((start, end))
    return trimmed


def sentences(text: str) -> list[str]:
    return [text[a:b] for a, b in sentence_spans(text)]


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in _STOPWORDS]


def overlap(claim: str, passage: str) -> float:
    """Share of the claim's content words that also appear in the passage (0 to 1)."""
    wanted = set(content_words(claim)) or set(words(claim))
    if not wanted:
        return 0.0
    return len(wanted & set(words(passage))) / len(wanted)


def count_words(text: str) -> int:
    return len(text.split())


def chunk_source(
    source: str,
    limit: int,
    overlap_sentences: int = 2,
    size_of: Callable[[str], int] = count_words,
) -> list[str]:
    """Split a long source into windows of whole sentences that overlap slightly.

    `size_of` measures a piece of text: words by default, or a tokenizer's count for a model.
    Anything longer than a window (tables, JSON) is halved until it fits, so nothing is dropped.
    """
    if size_of(source) <= limit:
        return [source]

    def fit(piece: str) -> list[tuple[str, int]]:
        size, tokens = size_of(piece), piece.split()
        if size <= limit:
            return [(piece, size)]
        if len(tokens) < 2:  # one enormous "word"
            half = len(piece) // 2
            return fit(piece[:half]) + fit(piece[half:])
        half = len(tokens) // 2
        return fit(" ".join(tokens[:half])) + fit(" ".join(tokens[half:]))

    pieces = [part for sentence in sentences(source) for part in fit(sentence)]
    chunks: list[str] = []
    current: list[tuple[str, int]] = []
    for piece, size in pieces:
        if current and sum(n for _, n in current) + size > limit:
            chunks.append(" ".join(p for p, _ in current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            while current and sum(n for _, n in current) + size > limit:
                current = current[1:]
        current.append((piece, size))
    chunks.append(" ".join(p for p, _ in current))
    return chunks
