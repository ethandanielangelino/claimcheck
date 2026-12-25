"""Every way of checking a claim, behind one small interface: predict(examples)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from .schema import Example, Prediction
from .text import chunk_source, overlap, sentences


class Method(Protocol):
    name: str
    local: bool  # runs on our own hardware, so cost = time x machine price

    def predict(self, examples: list[Example]) -> list[Prediction]: ...


class AlwaysSupported:
    """The floor. Any useful method must beat 50% balanced accuracy."""

    name = "always_supported"
    local = True

    def predict(self, examples: list[Example]) -> list[Prediction]:
        return [Prediction(1.0) for _ in examples]


class WordOverlap:
    """Share of the claim's content words found in the best-matching sentence or whole source."""

    name = "word_overlap"
    local = True

    def predict(self, examples: list[Example]) -> list[Prediction]:
        split: dict[str, list[str]] = {}
        out = []
        for ex in examples:
            if ex.source not in split:
                split[ex.source] = sentences(ex.source) or [ex.source]
            best = max(overlap(ex.claim, s) for s in split[ex.source])
            out.append(Prediction((best + overlap(ex.claim, ex.source)) / 2))
        return out


class MiniCheck:
    """lytang/MiniCheck-Flan-T5-Large, called the way its authors do.

    Sources are cut into 500-word chunks and the best-supported chunk counts. Follows
    https://github.com/Liyan06/MiniCheck (minicheck/inference.py).
    """

    name = "minicheck"
    local = True

    def __init__(self, batch_size: int = 16) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = "lytang/MiniCheck-Flan-T5-Large"
        self.tokenizer = AutoTokenizer.from_pretrained(ckpt)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(ckpt).to(self.device).eval()
        self.batch_size = batch_size

    def predict(self, examples: list[Example]) -> list[Prediction]:
        torch = self.torch
        pairs = [
            (i, f"predict: {chunk}{self.tokenizer.eos_token}{ex.claim}")
            for i, ex in enumerate(examples)
            for chunk in chunk_source(ex.source, 500, overlap_sentences=0)
        ]
        pairs.sort(key=lambda p: -len(p[1]))
        best = [0.0] * len(examples)
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            enc = self.tokenizer(
                [t for _, t in batch],
                max_length=2048,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            first = torch.zeros((len(batch), 1), dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = self.model(**enc, decoder_input_ids=first).logits.squeeze(1)
            # Token 3 means "not supported" and token 209 means "supported".
            probs = logits[:, [3, 209]].float().softmax(-1)[:, 1].tolist()
            for (i, _), p in zip(batch, probs, strict=True):
                best[i] = max(best[i], p)
        return [Prediction(p) for p in best]


def _load(name: str, **options: Any) -> Method:
    if name.startswith("gemini"):
        from .llm import GeminiJudge

        return GeminiJudge(name, **options)
    if name.startswith("claimcheck"):
        from .model import SmallModel

        return SmallModel.named(name)
    simple: dict[str, Callable[[], Method]] = {
        "always_supported": AlwaysSupported,
        "word_overlap": WordOverlap,
        "minicheck": MiniCheck,
    }
    return simple[name]()


def get_method(name: str, **options: Any) -> Method:
    try:
        return _load(name, **options)
    except KeyError:
        raise SystemExit(f"Unknown method: {name}") from None


def predictions_path(root: Path, method: str, dataset: str) -> Path:
    return root / "predictions" / method / f"{dataset}.jsonl"
