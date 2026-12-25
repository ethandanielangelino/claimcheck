"""The cost dial: the small model answers first, and only unsure claims go to a large model.

    python -m claimcheck.cascade --small claimcheck --large gemini-3.8-flash

It replays saved answers from both models, so moving the dial costs nothing. The recommended
setting is chosen on validation data, then shown on the test sets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import data, metrics
from .evaluate import choose_threshold, read
from .methods import predictions_path
from .paths import CONFIG, RESULTS

DIAL = [round(x / 20, 2) for x in range(21)]  # 0 = never ask the large model, 1 = always ask
GOOD_ENOUGH = 0.005  # take the cheapest setting within half a point of the best


def sureness(p: metrics.Floats, threshold: float) -> metrics.Floats:
    """0 = right on the cut-off, 1 = completely sure. Works for a cut-off that is not 0.5."""
    return np.where(p >= threshold, (p - threshold) / (1 - threshold), (threshold - p) / threshold)


def replay(
    small: list[dict[str, Any]],
    large: list[dict[str, Any]],
    small_cut: float,
    large_cut: float,
    small_ms: metrics.Floats,
    small_usd_per_second: float,
    large_ms: dict[str, float],
) -> list[dict[str, Any]]:
    """Score every dial position on the claims that both models answered."""
    by_id = {r["id"]: r for r in large}
    small = [r for r in small if r["id"] in by_id]
    gold = metrics.binary([r["gold"] for r in small])
    docs = [r["doc"] for r in small]
    p = np.array([r["p_supported"] for r in small])
    mine = (p >= small_cut).astype(np.int64)
    theirs = np.array([int(by_id[r["id"]]["p_supported"] >= large_cut) for r in small])
    usd = np.array([by_id[r["id"]].get("cost_usd", 0.0) for r in small])
    wait_large = np.array([large_ms[r["id"]] for r in small])
    # The small model is timed on a sample, so reuse those timings in turn.
    wait_small = np.resize(small_ms, len(small))
    sure = sureness(p, small_cut)
    points = []
    for dial in DIAL:
        ask = sure <= dial if dial > 0 else np.zeros(len(sure), dtype=bool)
        result, _ = metrics.balanced_accuracy(gold, np.where(ask, theirs, mine), docs, 2)
        wait = wait_small + np.where(ask, wait_large, 0)
        points.append(
            {
                "dial": dial,
                "share_sent": round(float(ask.mean()), 4),
                "balanced_accuracy": result.to_dict(),
                "usd_per_1000_claims": round(
                    float((usd * ask).mean() + wait_small.mean() / 1000 * small_usd_per_second)
                    * 1000,
                    6,
                ),
                "typical_ms": round(float(np.median(wait)), 1),
                "slowest_5pct_ms": round(float(np.percentile(wait, 95)), 1),
            }
        )
    return points


def recommend(validation: list[list[dict[str, Any]]]) -> float:
    average = np.mean(
        [[p["balanced_accuracy"]["value"] for p in points] for points in validation], 0
    )
    return DIAL[int(np.flatnonzero(average >= average.max() - GOOD_ENOUGH)[0])]


def build(small: str, large: str, root: Path = RESULTS) -> dict[str, Any]:
    price = json.loads((CONFIG / "pricing.json").read_text())["local_machine"]
    cut = choose_threshold(root, small)["value"]
    large_cut = choose_threshold(root, large)["value"]
    sets: dict[str, list[dict[str, Any]]] = {}
    for name in (*data.VAL_SETS, *data.TEST_SETS):
        a, b = predictions_path(root, small, name), predictions_path(root, large, name)
        if not (a.exists() and b.exists()):
            continue
        big = read(b)
        meta_a = json.loads(a.with_suffix(".meta.json").read_text())
        meta_b = json.loads(b.with_suffix(".meta.json").read_text())
        waits = dict(zip([r["id"] for r in big], meta_b["one_claim_ms"], strict=True))
        sets[name] = replay(
            read(a), big, cut, large_cut, np.array(meta_a["one_claim_ms"]),
            price["usd_per_hour"] / 3600, waits,
        )  # fmt: skip
    validation = [sets[n] for n in data.VAL_SETS if n in sets]
    if not validation or len(sets) == len(validation):
        raise SystemExit(
            f"Need saved answers from {small} and {large} on validation and test sets."
        )
    report = {
        "small": small,
        "large": large,
        "recommended_dial": recommend(validation),
        "chosen_on": list(data.VAL_SETS),
        "sets": sets,
    }
    (root / "cascade.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"Recommended dial: {report['recommended_dial']}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", default="claimcheck")
    parser.add_argument("--large", default="gemini-3.8-flash")
    args = parser.parse_args()
    build(args.small, args.large)
