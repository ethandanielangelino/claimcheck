"""The small model: read (claim, source) and give three probabilities.

One class serves every setting: PyTorch while training, ONNX Runtime on an ordinary CPU.
Long sources are cut into overlapping windows. The window that supports the claim best wins.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from tokenizers import Tokenizer

from .paths import STORE
from .schema import LABELS, Example, Prediction
from .text import chunk_source

MODELS = STORE / "models"
MAX_TOKENS = 1024
MAX_CLAIM_TOKENS = 256
Ids = npt.NDArray[np.int64]


class Encoder:
    """Turns (claim, source window) into token ids: [CLS] claim [SEP] source [SEP]."""

    def __init__(self, folder: Path, max_tokens: int = MAX_TOKENS) -> None:
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.max_tokens = max_tokens
        self.pad = self.tokenizer.token_to_id("[PAD]") or 0

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def windows(self, claim: str, source: str) -> list[str]:
        room = self.max_tokens - min(self.count(claim), MAX_CLAIM_TOKENS) - 8
        return chunk_source(source, room, size_of=self.count)

    def pair(self, claim: str, window: str) -> list[int]:
        ids = self.tokenizer.encode(claim, add_special_tokens=False).ids
        if len(ids) > MAX_CLAIM_TOKENS:
            claim = self.tokenizer.decode(ids[:MAX_CLAIM_TOKENS])
        return self.tokenizer.encode(claim, window).ids[: self.max_tokens]

    def pad_batch(self, rows: list[list[int]]) -> tuple[Ids, Ids]:
        width = max(map(len, rows))
        ids = np.full((len(rows), width), self.pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        return ids, mask


class OnnxBackend:
    def __init__(self, path: Path, threads: int = 0) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, ids: Ids, mask: Ids) -> npt.NDArray[np.float32]:
        return self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]


class TorchBackend:
    def __init__(self, folder: Path) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32)
        self.model = model.to(self.device).eval()

    def __call__(self, ids: Ids, mask: Ids) -> npt.NDArray[np.float32]:
        torch = self.torch
        with (
            torch.no_grad(),
            torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"),
        ):
            out = self.model(
                input_ids=torch.from_numpy(ids).to(self.device),
                attention_mask=torch.from_numpy(mask).to(self.device),
            )
        return out.logits.float().cpu().numpy()


def softmax(logits: npt.NDArray[Any], temperature: float = 1.0) -> npt.NDArray[Any]:
    z = logits / temperature
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class SmallModel:
    local = True

    def __init__(self, name: str, folder: Path, backend: Any, batch_size: int = 16) -> None:
        self.name = name
        self.encoder = Encoder(folder)
        self.backend = backend
        self.batch_size = batch_size
        settings = folder / "calibration.json"
        self.temperature = (
            json.loads(settings.read_text())["temperature"] if settings.exists() else 1.0
        )

    @classmethod
    def named(cls, name: str) -> SmallModel:
        """claimcheck-both-s0 runs PyTorch; add .onnx or .int8 to pick an exported file."""
        base, _, kind = name.partition(".")
        folder = MODELS / base
        if not folder.exists():
            raise SystemExit(f"No model in {folder}. Train it or unzip it there first.")
        files = {"onnx": "model.onnx", "int8": "model.int8.onnx"}
        backend = OnnxBackend(folder / files[kind]) if kind else TorchBackend(folder)
        return cls(name, folder, backend, batch_size=16 if kind else 32)

    def logits(self, pairs: list[tuple[str, str]]) -> npt.NDArray[np.float32]:
        """Raw scores for (claim, window) pairs, run longest first to waste little padding."""
        rows = [self.encoder.pair(c, w) for c, w in pairs]
        order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))
        out = np.zeros((len(rows), len(LABELS)), dtype=np.float32)
        for start in range(0, len(order), self.batch_size):
            part = order[start : start + self.batch_size]
            out[part] = self.backend(*self.encoder.pad_batch([rows[i] for i in part]))
        return out

    def predict(self, examples: list[Example]) -> list[Prediction]:
        pairs, owner = [], []
        for i, ex in enumerate(examples):
            for window in self.encoder.windows(ex.claim, ex.source):
                pairs.append((ex.claim, window))
                owner.append(i)
        probs = softmax(self.logits(pairs), self.temperature)
        best = np.zeros((len(examples), 2))
        np.maximum.at(best, np.array(owner), probs[:, :2])
        # Support in any window beats a conflict elsewhere, so the conflict takes what is left.
        return [Prediction(float(s), float(min(c, 1 - s))) for s, c in best]
