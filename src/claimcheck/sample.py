"""Make a SIMULATED cost dial so the site can be built before the real runs exist.

    python -m claimcheck.sample

The numbers describe no real model. The file says `"sample": true` and the site must show that.
The site ignores this file as soon as results/cascade.json exists.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from .cascade import recommend, replay
from .paths import RESULTS


def answers(rng: np.random.Generator, gold: Any, skill: float, usd: float) -> list[dict[str, Any]]:
    score = 1 / (1 + np.exp(-(rng.normal(0, 1.6, len(gold)) + skill * (2 * gold - 1))))
    return [
        {"id": str(i), "doc": str(i // 5), "gold": "supported" if g else "not_found",
         "p_supported": float(s), "cost_usd": usd}
        for i, (g, s) in enumerate(zip(gold, score, strict=True))
    ]  # fmt: skip


def main() -> None:
    rng = np.random.default_rng(7)
    sets = {}
    for name, small, large in (("sample_a", 1.5, 2.7), ("sample_b", 1.1, 2.4)):
        gold = (rng.random(1500) < 0.7).astype(int)
        waits = {str(i): float(w) for i, w in enumerate(rng.lognormal(7.2, 0.4, len(gold)))}
        sets[name] = replay(
            answers(rng, gold, small, 0.0), answers(rng, gold, large, 0.002), 0.5, 0.5,
            rng.lognormal(5, 0.4, 100), 0.03 / 3600, waits,
        )  # fmt: skip
    report = {
        "sample": True,
        "warning": "Simulated numbers from claimcheck.sample. They describe no real model.",
        "small": "a small model",
        "large": "a large model",
        "recommended_dial": recommend(list(sets.values())),
        "sets": sets,
    }
    folder = RESULTS / "samples"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cascade.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
