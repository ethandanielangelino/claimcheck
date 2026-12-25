"""Fine-tune ModernBERT to label (claim, source) pairs. Meant for a free Colab or Kaggle GPU.

    python -m claimcheck.train --smoke     # 5,000 examples: proves the code works, gives a time
    python -m claimcheck.train --suite     # the real comparison, then 3 seeds of the winner

Every choice (best checkpoint, best training mix, temperature) uses validation data only.
A finished run is skipped, so after a disconnect you can simply start the suite again.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import data, metrics
from .evaluate import machine
from .model import MAX_TOKENS, MODELS, Encoder, SmallModel, softmax
from .paths import RESULTS
from .schema import LABELS, SUPPORTED, Example
from .text import overlap

BASE_MODEL = "answerdotai/ModernBERT-base"
MIXES = {"vitaminc": (1.0, 0.0), "ragtruth": (0.0, 1.0), "both": (0.5, 0.5)}


@dataclass(frozen=True)
class Config:
    mix: str = "both"
    seed: int = 0
    examples: int = 40_000  # the same total for every mix, so the comparison is fair
    epochs: int = 2
    batch: int = 16
    learning_rate: float = 3e-5
    warmup: float = 0.1
    weight_decay: float = 0.01
    unsupported_share: float = 0.4  # RAGTruth has only about 12% unsupported claims
    micro_tokens: int = 8192  # padded tokens per forward pass; lower this if memory runs out
    checks: int = 4  # how many times to look at validation data
    val_n: int = 2000
    base: str = BASE_MODEL

    @property
    def name(self) -> str:
        return f"claimcheck-{self.mix}-s{self.seed}"


def training_set(cfg: Config) -> list[Example]:
    rng = random.Random(cfg.seed)
    share_v, share_r = MIXES[cfg.mix]
    picked: list[Example] = []
    if share_v:
        rows = data.load("vitaminc_train")
        picked += rng.sample(rows, min(len(rows), int(cfg.examples * share_v)))
    if share_r:
        rows = data.load("ragtruth_train")
        want = int(cfg.examples * share_r)
        bad = [e for e in rows if e.label != SUPPORTED]
        good = [e for e in rows if e.label == SUPPORTED]
        n_bad = min(len(bad), int(want * cfg.unsupported_share))
        picked += rng.sample(bad, n_bad) + rng.sample(good, min(len(good), want - n_bad))
    rng.shuffle(picked)
    return picked


def encode(encoder: Encoder, examples: list[Example]) -> list[tuple[list[int], int]]:
    """For a long source, train on the window that shares the most words with the claim."""
    rows = []
    for ex in examples:
        windows = encoder.windows(ex.claim, ex.source)
        window = (
            max(windows, key=lambda w: overlap(ex.claim, w)) if len(windows) > 1 else windows[0]
        )
        rows.append((encoder.pair(ex.claim, window), LABELS.index(ex.label)))
    return rows


def micro_batches(
    rows: list[tuple[list[int], int]], limit: int
) -> list[list[tuple[list[int], int]]]:
    """Cut one training step into pieces that fit in GPU memory. The maths does not change."""
    groups: list[list[tuple[list[int], int]]] = []
    for row in sorted(rows, key=lambda r: -len(r[0])):
        if groups and len(groups[-1][0][0]) * (len(groups[-1]) + 1) <= limit:
            groups[-1].append(row)
        else:
            groups.append([row])
    return groups


def validation_logits(
    checker: SmallModel, val: dict[str, list[Example]]
) -> dict[str, dict[str, Any]]:
    out = {}
    for name, examples in val.items():
        preds = checker.predict(examples)
        out[name] = {
            "gold": metrics.binary([e.label for e in examples]),
            "p": np.array([p.p_supported for p in preds]),
        }
    return out


def validation_score(checker: SmallModel, val: dict[str, list[Example]]) -> dict[str, float]:
    results = validation_logits(checker, val)
    threshold, mean = metrics.best_threshold([(r["gold"], r["p"]) for r in results.values()])
    scores = {"mean": round(mean, 4), "threshold": threshold}
    for name, r in results.items():
        pred = (r["p"] >= threshold).astype(np.int64)
        docs = [str(i) for i in range(len(pred))]
        table = metrics.per_doc_confusion(r["gold"], pred, docs, 2).sum(0)
        scores[name] = round(float((table.diagonal() / table.sum(-1)).mean()), 4)
    return scores


def fit_temperature(logits: Any, gold: Any) -> float:
    """One number that softens (above 1) or sharpens (below 1) the stated confidence."""
    grid = np.exp(np.linspace(np.log(0.3), np.log(8), 200))
    losses = [-np.log(softmax(logits, t)[np.arange(len(gold)), gold] + 1e-12).mean() for t in grid]
    return round(float(grid[int(np.argmin(losses))]), 4)


def calibrate(checker: SmallModel, val: dict[str, list[Example]]) -> dict[str, Any]:
    """Fit on one half of the validation data and report the effect on the other half."""
    rows = [e for examples in val.values() for e in examples]
    pairs = []
    for ex in rows:
        windows = checker.encoder.windows(ex.claim, ex.source)
        pairs.append((ex.claim, max(windows, key=lambda w: overlap(ex.claim, w))))
    logits = checker.logits(pairs)
    gold = np.array([LABELS.index(e.label) for e in rows])
    fit = np.array([int(e.doc_id, 16) % 2 == 0 for e in rows])  # halves share no document
    temperature = fit_temperature(logits[fit], gold[fit])
    report: dict[str, Any] = {"temperature": temperature, "claims_fit": int(fit.sum())}
    for label, t in (("before", 1.0), ("after", temperature)):
        probs = softmax(logits[~fit], t)
        right = (probs.argmax(-1) == gold[~fit]).astype(float)
        report[label] = {
            "calibration_error": round(metrics.calibration_error(right, probs.max(-1)), 4),
            "bins": metrics.calibration_bins(right, probs.max(-1)),
        }
    return report


def train(cfg: Config, out_root: Path = MODELS, val_sets: Any = None) -> dict[str, Any]:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    folder = out_root / cfg.name
    done = folder / "training.json"
    if done.exists():
        print(f"{cfg.name}: already finished, skipping")
        return json.loads(done.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and cfg.base == BASE_MODEL:
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")

    AutoTokenizer.from_pretrained(cfg.base).save_pretrained(folder)
    encoder = Encoder(folder)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.base,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)},
        dtype=torch.float32,
    ).to(device)

    examples = training_set(cfg)
    rows = encode(encoder, examples)
    counts = np.bincount([y for _, y in rows], minlength=len(LABELS))
    weights = torch.tensor(len(rows) / (len(LABELS) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device), reduction="sum")
    val = val_sets or {name: data.sample(name, cfg.val_n) for name in data.VAL_SETS}

    steps_per_epoch = len(rows) // cfg.batch
    total = steps_per_epoch * cfg.epochs
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
    )
    schedule = get_linear_schedule_with_warmup(optimizer, int(total * cfg.warmup), total)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    print(f"{cfg.name}: {len(rows):,} examples {dict(zip(LABELS, counts.tolist(), strict=True))}, "
          f"{total:,} steps on {machine()}", flush=True)  # fmt: skip

    def logits_of(ids: Any, mask: Any) -> Any:
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            return model(
                input_ids=torch.from_numpy(ids).to(device),
                attention_mask=torch.from_numpy(mask).to(device),
            ).logits.float()

    def without_gradients(ids: Any, mask: Any) -> Any:
        with torch.no_grad():
            return logits_of(ids, mask).cpu().numpy()

    live = SmallModel(cfg.name, folder, without_gradients, batch_size=32)

    check_at = {max(1, round(total * (i + 1) / cfg.checks)) for i in range(cfg.checks)}
    history: list[dict[str, Any]] = []
    best = -1.0
    started, step, running = time.time(), 0, 0.0
    for epoch in range(cfg.epochs):
        order = np.random.default_rng([cfg.seed, epoch]).permutation(len(rows))
        for b in range(steps_per_epoch):
            batch = [rows[i] for i in order[b * cfg.batch : (b + 1) * cfg.batch]]
            model.train()
            norm = float(weights[[y for _, y in batch]].sum())
            step_loss = 0.0
            for group in micro_batches(batch, cfg.micro_tokens):
                ids, mask = encoder.pad_batch([r for r, _ in group])
                gold = torch.tensor([y for _, y in group], device=device)
                loss = loss_fn(logits_of(ids, mask), gold) / norm
                scaler.scale(loss).backward()
                step_loss += float(loss.detach())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
            step += 1
            running = step_loss if step == 1 else 0.98 * running + 0.02 * step_loss
            if step % 100 == 0:
                left = (time.time() - started) / step * (total - step) / 60
                print(f"  step {step:,}/{total:,}  loss {running:.3f}  about {left:.0f} min left",
                      flush=True)  # fmt: skip
            if step in check_at:
                model.eval()
                scores = validation_score(live, val)
                history.append({"step": step, "loss": round(running, 4), **scores})
                print(f"  validation {scores}", flush=True)
                if scores["mean"] > best:
                    best = scores["mean"]
                    model.save_pretrained(folder)

    minutes = (time.time() - started) / 60
    model.cpu()
    from .model import TorchBackend

    checker = SmallModel(cfg.name, folder, TorchBackend(folder), batch_size=32)
    calibration = calibrate(checker, val)
    (folder / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    report = {
        "name": cfg.name,
        "config": asdict(cfg),
        "max_tokens": MAX_TOKENS,
        "label_counts": dict(zip(LABELS, counts.tolist(), strict=True)),
        "history": history,
        "best_validation": best,
        "calibration": calibration,
        "minutes": round(minutes, 1),
        "machine": machine(),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    done.write_text(json.dumps(report, indent=2) + "\n")
    return report


def suite(examples: int, seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, Any]:
    """Compare the three mixes on validation data, then repeat the winner with more seeds."""
    runs = [train(Config(mix=mix, examples=examples)) for mix in MIXES]
    winner = max(runs, key=lambda r: r["best_validation"])
    mix = winner["config"]["mix"]
    runs += [train(Config(mix=mix, seed=s, examples=examples)) for s in seeds if s != 0]
    # Seed 0 is the released model, fixed in advance. Picking the luckiest seed would flatter it.
    final = MODELS / "claimcheck"
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(MODELS / winner["name"], final)
    report = {
        "winner": mix,
        "chosen_by": "highest average balanced accuracy on the two validation sets",
        "released": winner["name"],
        "runs": runs,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Winner:", mix, {r["name"]: r["best_validation"] for r in runs})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--examples", type=int, default=Config.examples)
    args = parser.parse_args()
    if args.smoke:
        out = MODELS / "smoke"
        shutil.rmtree(out, ignore_errors=True)
        report = train(Config(examples=5000, epochs=1, checks=2, val_n=500), out)
        full = report["minutes"] * (args.examples * Config.epochs / 5000)
        print(
            f"Smoke test: {report['minutes']} min. One full run of 'both' is about {full:.0f} min."
        )
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "training_smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.suite:
        suite(args.examples)


if __name__ == "__main__":
    main()
