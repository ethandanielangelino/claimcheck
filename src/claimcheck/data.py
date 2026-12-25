"""Load each public dataset into one shared format, and make sure nothing leaks.

Run `python -m claimcheck.data` to build store/processed/*.jsonl and results/data_report.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import urllib.request
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download

from .claims import claim_spans
from .paths import PROCESSED, RESULTS, ROOT, STORE
from .schema import CONTRADICTED, NOT_FOUND, SUPPORTED, UNSUPPORTED, Example
from .text import doc_hash, normalise

VITAMINC_REV = "be6febb761b0b2807687e61e0b5282e459df2fa0"
RAGTRUTH_REV = "eb4f4b9d1b68eb7092d3e1a61c0cd82d9808737b"
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
VAL_SHARE = 0.10
SHINGLE = 13  # words in a row; long enough that a match is a copy, not a coincidence
OVERLAP_LIMIT = 0.30  # a test document is dropped if this share of it appears in training

TEST_SETS = (
    "vitaminc_test",
    "ragtruth_test",
    "scifact",
    "aggrefact_dev",
    "aggrefact_test",
    "sg_health",
)
VAL_SETS = ("vitaminc_val", "ragtruth_val")


# ---------- reading and writing ----------


def save(name: str, examples: Iterable[Example]) -> int:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(PROCESSED / f"{name}.jsonl", "w") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def available(name: str) -> bool:
    if name == "sg_health":
        return (ROOT / "sg_health" / "labels" / "ethan.json").exists()
    return (PROCESSED / f"{name}.jsonl").exists() or name.startswith("fixture")


def load(name: str) -> list[Example]:
    if name == "sg_health":
        from .sg_health import load_examples

        return load_examples()
    path = PROCESSED / f"{name}.jsonl"
    if name.startswith("fixture"):
        path = ROOT / "tests" / "data" / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `python -m claimcheck.data` first.")
    with open(path) as f:
        return [Example(**json.loads(line)) for line in f]


def stable_order(examples: list[Example], seed: str = "claimcheck") -> list[Example]:
    """Shuffle by a hash of the id, so the first N are the same on every machine."""
    return sorted(examples, key=lambda e: hashlib.sha1(f"{seed}:{e.id}".encode()).hexdigest())


def sample(name: str, n: int | None) -> list[Example]:
    """First n examples in the fixed order. AggreFact is sampled evenly from its 11 parts."""
    examples = stable_order(load(name))
    if n is None or n >= len(examples):
        return examples
    if not name.startswith("aggrefact"):
        return examples[:n]
    subsets = sorted({e.subset for e in examples})
    per_subset = max(1, n // len(subsets))
    seen: Counter[str] = Counter()
    picked = []
    for ex in examples:
        if seen[ex.subset] < per_subset:
            seen[ex.subset] += 1
            picked.append(ex)
    return picked


# ---------- VitaminC ----------


def _vitaminc(split: str) -> list[Example]:
    path = hf_hub_download(
        "tals/vitaminc", f"{split}.jsonl", repo_type="dataset", revision=VITAMINC_REV
    )
    names = {"SUPPORTS": SUPPORTED, "REFUTES": CONTRADICTED, "NOT ENOUGH INFO": NOT_FOUND}
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out.append(
                Example(
                    id=f"vitaminc:{r['unique_id']}",
                    dataset="vitaminc",
                    doc_id=doc_hash(r["page"]),  # one Wikipedia page counts as one document
                    source=r["evidence"],
                    claim=r["claim"],
                    label=names[r["label"]],
                    subset=r["revision_type"],
                )
            )
    return out


# ---------- RAGTruth ----------


def label_span(spans: list[dict[str, Any]], start: int, end: int) -> str:
    """Label a sentence from the marked invented parts that touch it.

    A partly wrong sentence is not supported. Conflict outranks missing (docs/LABELS.md).
    """
    kinds = [
        s["label_type"] for s in spans if min(end, s["end"]) - max(start, s["start"]) >= 3
    ]  # 3 characters: ignores spans that only touch a full stop or space
    if any("Conflict" in k for k in kinds):
        return CONTRADICTED
    return NOT_FOUND if kinds else SUPPORTED


def _ragtruth(split: str) -> tuple[list[Example], dict[str, int]]:
    path = hf_hub_download(
        "wandb/RAGTruth-processed",
        f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=RAGTRUTH_REV,
    )
    out: list[Example] = []
    stats: Counter[str] = Counter()
    for r in pd.read_parquet(path).itertuples():
        if r.quality != "good":
            stats["answers_skipped_bad_quality"] += 1
            continue
        spans = json.loads(str(r.hallucination_labels))
        text, source = str(r.output), str(r.context)
        doc = doc_hash(source)
        covered = set()
        for i, (a, b) in enumerate(claim_spans(text)):
            label = label_span(spans, a, b)
            covered |= {
                j for j, s in enumerate(spans) if min(b, s["end"]) - max(a, s["start"]) >= 3
            }
            out.append(
                Example(
                    id=f"ragtruth:{split}:{r.id}:{i}",
                    dataset="ragtruth",
                    doc_id=doc,
                    source=source,
                    claim=text[a:b],
                    label=label,
                    subset=str(r.task_type),
                )
            )
        stats["marked_parts"] += len(spans)
        stats["marked_parts_outside_any_claim"] += len(spans) - len(covered)
    return out, dict(stats)


# ---------- SciFact ----------


def _scifact() -> list[Example]:
    """The Hugging Face copy is a loading script that Datasets 5 cannot run, so use the original.

    The official test labels were never released. We never train on SciFact, so its labelled
    train and dev claims are both safe to use as a test set.
    """
    raw = STORE / "raw" / "scifact"
    archive = raw / "data.tar.gz"
    if not (raw / "data" / "corpus.jsonl").exists():
        raw.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            urllib.request.urlretrieve(SCIFACT_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(raw, filter="data")
    with open(raw / "data" / "corpus.jsonl") as f:
        corpus = {str(d["doc_id"]): d for d in map(json.loads, f)}
    out = []
    for split in ("train", "dev"):
        with open(raw / "data" / f"claims_{split}.jsonl") as f:
            for c in map(json.loads, f):
                for doc in map(str, dict.fromkeys(c["cited_doc_ids"])):
                    found = c["evidence"].get(doc)
                    label = NOT_FOUND
                    if found:
                        label = SUPPORTED if found[0]["label"] == "SUPPORT" else CONTRADICTED
                    article = corpus[doc]
                    out.append(
                        Example(
                            id=f"scifact:{split}:{c['id']}:{doc}",
                            dataset="scifact",
                            doc_id=doc,
                            source=article["title"] + "\n" + " ".join(article["abstract"]),
                            claim=c["claim"],
                            label=label,
                            subset=split,
                        )
                    )
    return out


# ---------- LLM-AggreFact (testing only; its licence forbids training) ----------


def _aggrefact(split: str) -> list[Example]:
    from datasets import load_dataset

    rows = load_dataset("lytang/LLM-AggreFact", split=split, token=os.environ["HF_TOKEN"])
    return [
        Example(
            id=f"aggrefact:{split}:{i}",
            dataset=f"aggrefact_{split}",
            doc_id=doc_hash(r["doc"]),
            source=r["doc"],
            claim=r["claim"],
            label=SUPPORTED if int(r["label"]) == 1 else UNSUPPORTED,
            subset=r["dataset"],
        )
        for i, r in enumerate(rows)
    ]


# ---------- leak checks ----------


def shingles(text: str) -> set[int]:
    w = normalise(text).split()
    if len(w) < SHINGLE:
        return {hash(" ".join(w))}
    return {hash(" ".join(w[i : i + SHINGLE])) for i in range(len(w) - SHINGLE + 1)}


class OverlapChecker:
    """Finds test documents that repeat text we trained on, even when the formatting differs."""

    def __init__(self, training: Iterable[Example]) -> None:
        self.seen: set[int] = set()
        for source in {e.source for e in training}:
            self.seen |= shingles(source)

    def share_seen(self, source: str) -> float:
        s = shingles(source)
        return len(s & self.seen) / len(s)

    def split(self, examples: list[Example]) -> tuple[list[Example], list[Example]]:
        share = {src: self.share_seen(src) for src in {e.source for e in examples}}
        clean = [e for e in examples if share[e.source] < OVERLAP_LIMIT]
        leaked = [e for e in examples if share[e.source] >= OVERLAP_LIMIT]
        return clean, leaked


def _describe(examples: list[Example]) -> dict[str, Any]:
    return {
        "claims": len(examples),
        "documents": len({e.doc_id for e in examples}),
        "labels": dict(Counter(e.label for e in examples)),
        "parts": dict(Counter(e.subset for e in examples)),
    }


def build() -> dict[str, Any]:
    report: dict[str, Any] = {"sets": {}, "leaks_removed": {}, "ragtruth_conversion": {}}

    def keep(name: str, examples: list[Example]) -> None:
        save(name, examples)
        report["sets"][name] = _describe(examples)
        print(f"{name:16s} {len(examples):7d} claims", flush=True)

    vitaminc_train = _vitaminc("train")
    train_pages = {e.doc_id for e in vitaminc_train}
    keep("vitaminc_train", vitaminc_train)
    seen_pages = set(train_pages)
    for split, name in (("dev", "vitaminc_val"), ("test", "vitaminc_test")):
        rows = _vitaminc(split)
        clean = [e for e in rows if e.doc_id not in seen_pages]
        report["leaks_removed"][f"{name}: Wikipedia page used earlier"] = len(rows) - len(clean)
        seen_pages |= {e.doc_id for e in clean}
        keep(name, clean)

    rag, stats = _ragtruth("train")
    report["ragtruth_conversion"]["train"] = stats
    # The six AI answers about one source must stay on the same side of the split.
    val_docs = {
        d
        for d in {e.doc_id for e in rag}
        if int(hashlib.sha1(d.encode()).hexdigest(), 16) % 1000 < VAL_SHARE * 1000
    }
    rag_train = [e for e in rag if e.doc_id not in val_docs]
    keep("ragtruth_train", rag_train)
    keep("ragtruth_val", [e for e in rag if e.doc_id in val_docs])

    checker = OverlapChecker(rag)  # train and validation sources both count as seen

    def keep_unseen(name: str, rows: list[Example]) -> None:
        clean, leaked = checker.split(rows)
        report["leaks_removed"][f"{name}: source text seen in RAGTruth training"] = {
            "claims": len(leaked),
            "parts": dict(Counter(e.subset for e in leaked)),
        }
        keep(name, clean)

    rag_test, stats = _ragtruth("test")
    report["ragtruth_conversion"]["test"] = stats
    keep_unseen("ragtruth_test", rag_test)
    keep_unseen("scifact", _scifact())

    if os.environ.get("HF_TOKEN"):
        for split in ("dev", "test"):
            keep_unseen(f"aggrefact_{split}", _aggrefact(split))
    else:
        report["waiting"] = ["LLM-AggreFact: needs HF_TOKEN with the dataset terms accepted"]
        print("LLM-AggreFact skipped: no HF_TOKEN in .env.local")

    RESULTS.mkdir(exist_ok=True)
    Path(RESULTS / "data_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    build()
