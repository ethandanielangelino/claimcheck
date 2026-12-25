"""The one evaluation script. Every method goes through it.

    python -m claimcheck.evaluate --method word_overlap        # run a method, save its answers
    python -m claimcheck.evaluate --score                      # turn saved answers into tables

Running and scoring are separate, so anyone can recompute every number without a GPU or a key.
Saved answers hold ids and probabilities only, never dataset text.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from . import data, metrics
from .methods import Method, get_method, predictions_path
from .paths import CONFIG, RESULTS
from .schema import LABELS, UNSUPPORTED, Prediction

DEFAULT_N = 3000
TIMED_CLAIMS = 100
SHOWN = {
    "always_supported": "Always say supported",
    "word_overlap": "Word overlap",
    "minicheck": "MiniCheck (Flan-T5-Large)",
    "claimcheck": "ClaimCheck (mine)",
}


def machine() -> str:
    kind = f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPU cores"
    try:
        import torch

        if torch.cuda.is_available():
            return f"{torch.cuda.get_device_name(0)} ({kind})"
    except ImportError:
        pass
    return kind


def run(method: Method, name: str, n: int | None, root: Path = RESULTS) -> Path:
    examples = data.sample(name, n)
    started = time.perf_counter()
    predictions = method.predict(examples)
    seconds = time.perf_counter() - started
    timings: list[float] = []
    if method.local:  # one claim at a time, as a visitor would experience it
        method.predict(examples[:1])  # warm-up
        for ex in examples[:TIMED_CLAIMS]:
            t = time.perf_counter()
            method.predict([ex])
            timings.append((time.perf_counter() - t) * 1000)
    else:
        timings = list(getattr(method, "latencies_ms", []))
    path = predictions_path(root, method.name, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for ex, p in zip(examples, predictions, strict=True):
            row = {
                "id": ex.id,
                "doc": ex.doc_id,
                "part": ex.subset,
                "gold": ex.label,
                "p_supported": round(p.p_supported, 5),
                "p_contradicted": None if p.p_contradicted is None else round(p.p_contradicted, 5),
            }
            if p.cost_usd:
                row["cost_usd"] = round(p.cost_usd, 8)
            f.write(json.dumps(row) + "\n")
    meta = {
        "method": method.name,
        "dataset": name,
        "claims": len(examples),
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": machine(),
        "local": method.local,
        "batch_seconds": round(seconds, 2),
        "one_claim_ms": [round(t, 3) for t in timings],
    }
    path.with_suffix(".meta.json").write_text(json.dumps(meta) + "\n")
    print(f"{method.name:18s} {name:16s} {len(examples):6d} claims in {seconds:6.1f} s", flush=True)
    return path


def read(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def _p(rows: list[dict[str, Any]]) -> metrics.Floats:
    return np.array([r["p_supported"] for r in rows], dtype=float)


def choose_threshold(root: Path, method: str) -> dict[str, Any]:
    """Chosen on validation data only, never on a test set."""
    if method == "always_supported" or method.startswith("gemini"):
        return {"value": 0.5, "chosen_on": "fixed in advance"}
    sets = []
    for name in data.VAL_SETS:
        path = predictions_path(root, method, name)
        if path.exists():
            rows = read(path)
            sets.append((metrics.binary([r["gold"] for r in rows]), _p(rows)))
    if not sets:
        return {"value": 0.5, "chosen_on": "default, no validation run found"}
    value, score = metrics.best_threshold(sets)
    return {
        "value": value,
        "chosen_on": " + ".join(data.VAL_SETS),
        "validation_score": round(score, 4),
    }


def score_rows(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    gold = [r["gold"] for r in rows]
    docs = [r["doc"] for r in rows]
    p = _p(rows)
    g, pred = metrics.binary(gold), (p >= threshold).astype(np.int64)
    result, draws = metrics.balanced_accuracy(g, pred, docs, 2)
    out: dict[str, Any] = {
        "claims": len(rows),
        "documents": len(set(docs)),
        "balanced_accuracy": result.to_dict(),
        "unsupported_caught": round(float((pred[g == 0] == 0).mean()), 4)
        if (g == 0).any()
        else None,
        "supported_passed": round(float((pred[g == 1] == 1).mean()), 4) if (g == 1).any() else None,
        "auroc": round(float(roc_auc_score(g, p)), 4) if len(set(g)) == 2 else None,
        "_draws": draws,
    }
    three = UNSUPPORTED not in gold and all(r["p_contradicted"] is not None for r in rows)
    if three:
        labels = [Prediction(r["p_supported"], r["p_contradicted"]).label(threshold) for r in rows]
        r3, _ = metrics.balanced_accuracy(
            metrics.three_way(gold), metrics.three_way(labels), docs, 3
        )
        out["three_label_balanced_accuracy"] = r3.to_dict()
        table = metrics.per_doc_confusion(
            metrics.three_way(gold), metrics.three_way(labels), docs, 3
        ).sum(0)
        out["confusion"] = {
            "labels": list(LABELS),
            "rows_true_columns_predicted": table.astype(int).tolist(),
        }
    return out


def score(root: Path = RESULTS) -> dict[str, Any]:
    pricing = json.loads((CONFIG / "pricing.json").read_text())
    summary: dict[str, Any] = {
        "machine_prices": {k: pricing[k] for k in ("local_machine", "gpu_machine")},
        "methods": {},
    }
    folder = root / "predictions"
    for method_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        method = method_dir.name
        threshold = choose_threshold(root, method)
        entry: dict[str, Any] = {
            "name": SHOWN.get(method, method),
            "threshold": threshold,
            "datasets": {},
        }
        for path in sorted(method_dir.glob("*.jsonl")):
            if path.stem in data.VAL_SETS:
                continue
            rows = read(path)
            meta = json.loads(path.with_suffix(".meta.json").read_text())
            scored = score_rows(rows, threshold["value"])
            draws = scored.pop("_draws")
            if path.stem.startswith("aggrefact"):
                parts = {}
                part_draws = []
                for part in sorted({r["part"] for r in rows}):
                    s = score_rows([r for r in rows if r["part"] == part], threshold["value"])
                    part_draws.append(s.pop("_draws"))
                    parts[part] = s
                draws = np.nanmean(np.stack(part_draws), axis=0)
                low, high = np.nanpercentile(draws, [2.5, 97.5])
                mean = float(np.mean([s["balanced_accuracy"]["value"] for s in parts.values()]))
                scored["balanced_accuracy"] = metrics.Range(mean, low, high).to_dict()
                scored["parts"] = parts
                scored["note"] = "average over the parts, each counted equally"
            ms = np.array(meta["one_claim_ms"] or [np.nan])
            if meta["local"]:
                kind = (
                    "gpu_machine" if re.search("Tesla|NVIDIA", meta["machine"]) else "local_machine"
                )
                cost = float(ms.mean()) / 1000 * pricing[kind]["usd_per_hour"] / 3600 * 1000
            else:
                cost = sum(r.get("cost_usd", 0.0) for r in rows) / len(rows) * 1000
            scored["speed"] = {
                "typical_ms": round(float(np.median(ms)), 3),
                "slowest_5pct_ms": round(float(np.percentile(ms, 95)), 3),
                "machine": meta["machine"] if meta["local"] else "provider API",
            }
            scored["usd_per_1000_claims"] = round(cost, 6)
            scored["run_at"] = meta["run_at"]
            entry["datasets"][path.stem] = scored
        summary["methods"][method] = entry
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / "TABLE.md").write_text(to_markdown(summary))
    return summary


def to_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Results",
        "",
        "Made by `python -m claimcheck.evaluate --score`. Do not edit by hand.",
        "",
        "Balanced accuracy, with a 95% range from re-drawing whole documents. 50% is a coin flip.",
        "For local methods the cost is measured time multiplied by the machine price in",
        "`config/pricing.json`.",
        "",
        "| Data | Method | Claims (documents) | Balanced accuracy | Three-label | Unsupported caught | $ per 1,000 | Typical / slowest 5% |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def pct(r: dict[str, float] | None) -> str:
        if not r:
            return "n/a"
        return f"{r['value']:.1%} ({r['low']:.1%} to {r['high']:.1%})"

    names = sorted({d for m in summary["methods"].values() for d in m["datasets"]})
    for name in names:
        for m in summary["methods"].values():
            s = m["datasets"].get(name)
            if not s:
                continue
            caught = "n/a" if s["unsupported_caught"] is None else f"{s['unsupported_caught']:.1%}"
            speed = s["speed"]
            lines.append(
                f"| {name} | {m['name']} | {s['claims']:,} ({s['documents']:,}) "
                f"| {pct(s['balanced_accuracy'])} | {pct(s.get('three_label_balanced_accuracy'))} "
                f"| {caught} | {s['usd_per_1000_claims']:.5f} "
                f"| {speed['typical_ms']:.1f} / {speed['slowest_5pct_ms']:.1f} ms |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--sets", nargs="*", help="default: validation and every test set built")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="claims per data set; 0 = all")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--approve-cost", action="store_true", help="allow over 200 paid calls")
    args = parser.parse_args()
    names = args.sets or [s for s in (*data.VAL_SETS, *data.TEST_SETS) if data.available(s)]
    for method_name in args.method:
        options = {"approved": args.approve_cost} if method_name.startswith("gemini") else {}
        method = get_method(method_name, **options)
        for name in names:
            run(method, name, args.n or None, args.results)
    if args.score:
        score(args.results)
        print((args.results / "TABLE.md").read_text())


if __name__ == "__main__":
    main()
