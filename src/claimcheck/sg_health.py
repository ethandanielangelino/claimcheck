"""SG Health 200: our own test set, from AI summaries of open-licence papers about Singapore.

python -m claimcheck.sg_health documents                     # 50 short excerpts, CC BY only
python -m claimcheck.sg_health summarise --model gemini-3.8-flash
python -m claimcheck.sg_health claims                        # pick the 200 claims to label
python -m claimcheck.sg_health page --who ethan              # make the labelling page
python -m claimcheck.sg_health agreement                     # Cohen's kappa
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .claims import claim_spans
from .paths import CONFIG, RESULTS, ROOT
from .schema import LABELS, Example
from .text import overlap

FOLDER = ROOT / "sg_health"
API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOPICS = [
    "health",
    "dengue",
    "diabetes",
    "vaccination",
    "screening",
    "ageing",
    "elderly",
    "hospital",
    "patients",
]
QUERY = (
    f"singapore[title] AND ({' OR '.join(t + '[title]' for t in TOPICS)}) "
    'AND "cc by license"[filter] AND 2021:2026[pubdate]'
)
DOCUMENTS = 50  # the public report uses all 50; the labelled set uses the first 25
LABELLED_DOCUMENTS = 25
MAX_WORDS = 600
CLAIMS = 200
SHARED_CLAIMS = 60  # also labelled by a second person


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def fingerprint(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


# ---------- documents ----------


def _ncbi(tool: str, **fields: str) -> bytes:
    body = urllib.parse.urlencode({"db": "pmc", **fields}).encode()
    request = urllib.request.Request(
        f"{API}/{tool}.fcgi", body, headers={"User-Agent": "claimcheck-research/0.1"}
    )
    with urllib.request.urlopen(request, timeout=60) as reply:
        return reply.read()


def _plain(node: ET.Element) -> str:
    """Paragraph text without citation markers, tables or formulas."""
    parts = [node.text or ""]
    for child in node:
        if child.tag not in {"xref", "table-wrap", "fig", "disp-formula", "inline-formula"}:
            parts.append(_plain(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _tidy(text: str) -> str:
    text = re.sub(r"[\[(][\s,;–-]*[\])]", "", text)  # brackets left empty by removed citations
    text = re.sub(r"\s+", " ", text)
    return re.sub(r" ([.,;:])", r"\1", text).strip()


def excerpt(root: ET.Element) -> str:
    """The abstract, then whole paragraphs of the opening section up to 600 words."""
    abstract = root.find(".//abstract")
    paragraphs = [] if abstract is None else [_tidy(_plain(p)) for p in abstract.iter("p")]
    first = root.find(".//body/sec")
    if first is not None:
        paragraphs += [_tidy(_plain(p)) for p in first.iter("p")]
    kept: list[str] = []
    for p in filter(None, paragraphs):
        if sum(len(k.split()) for k in kept) + len(p.split()) > MAX_WORDS:
            break
        kept.append(p)
    return "\n".join(kept)


def _document(article: ET.Element) -> dict[str, Any] | None:
    """None if the paper is unsuitable: not plain CC BY, or too little text."""
    licence = " ".join(e.text or "" for e in article.iter() if e.tag.endswith("license_ref"))
    if not re.search(r"creativecommons\.org/licenses/by/", licence):
        return None  # CC BY-NC and CC BY-ND have other addresses
    text = excerpt(article)
    ids = {
        e.get("pub-id-type"): (e.text or "").strip()
        for e in article.findall(".//front//article-id")
    }
    number = re.sub(r"\D", "", ids.get("pmcid") or ids.get("pmc") or ids.get("pmcaid") or "")
    title = article.find(".//front//article-title")
    if len(text.split()) < 250 or not number or title is None:
        return None
    names = [
        f"{n.findtext('surname', '')} {n.findtext('given-names', '')[:1]}".strip()
        for n in article.findall(".//front//contrib[@contrib-type='author']/name")
    ]
    return {
        "doc_id": f"PMC{number}",
        "title": _tidy(_plain(title)).rstrip("."),
        "authors": names[0] + (" et al." if len(names) > 1 else "") if names else "",
        "published": article.findtext(".//front//pub-date/year", ""),
        "url": f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{number}/",
        "doi": ids.get("doi", ""),
        "licence": licence.split()[0],
        "excerpt": text,
    }


def fetch_documents() -> None:
    found = json.loads(_ncbi("esearch", term=QUERY, retmode="json", retmax="1000"))
    ids = sorted(found["esearchresult"]["idlist"], key=fingerprint)
    # A hash order means nobody, including me, picked the easy documents.
    rows: list[dict[str, Any]] = []
    for start in range(0, len(ids), 20):
        xml = ET.fromstring(_ncbi("efetch", id=",".join(ids[start : start + 20]), retmode="xml"))
        rows += [d for d in map(_document, xml.findall("article")) if d]
        if len(rows) >= DOCUMENTS:
            break
    rows = rows[:DOCUMENTS]
    write(FOLDER / "documents.jsonl", rows)
    words = sorted(len(r["excerpt"].split()) for r in rows)
    print(f"{len(ids)} matches, kept {len(rows)}, {words[0]} to {words[-1]} words each")


# ---------- summaries ----------


def _summarise_gemini(model: str, prompt: str) -> tuple[str, float]:
    import os

    from google import genai

    from .llm import cost, spend_limit, tier

    if tier() == "paid" and spend_limit() <= 0:
        raise SystemExit("The spending limit is $0, so nothing was sent.")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    reply = client.models.generate_content(model=model, contents=prompt)
    u = reply.usage_metadata
    tokens_out = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0
    return reply.text or "", cost(model, (u.prompt_token_count or 0) if u else 0, tokens_out)


def _summarise_open(model: str) -> Any:
    """An open model from Hugging Face, for example hf:Qwen/Qwen3-4B. Needs a GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("Open models need a GPU. Run this step in Colab or Kaggle.")
    name = model.removeprefix("hf:")
    tokenizer = AutoTokenizer.from_pretrained(name)
    net = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("cuda").eval()

    def ask(_: str, prompt: str) -> tuple[str, float]:
        encoded: Any = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
        )
        ids = encoded.to("cuda")
        with torch.no_grad():
            out = net.generate(**ids, max_new_tokens=400, do_sample=False)
        return str(
            tokenizer.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
        ), 0.0

    return ask


def summarise(model: str) -> None:
    ask = _summarise_open(model) if model.startswith("hf:") else _summarise_gemini
    prompt = (CONFIG / "prompts" / "summary_v1.txt").read_text()
    path = FOLDER / "summaries.jsonl"
    rows = read(path)
    have = {(r["doc_id"], r["model"]) for r in rows}
    for doc in read(FOLDER / "documents.jsonl"):
        if (doc["doc_id"], model) in have:
            continue
        text, usd = ask(model, f"{prompt}\n<document>\n{doc['excerpt']}\n</document>")
        rows.append(
            {
                "doc_id": doc["doc_id"],
                "model": model,
                "prompt": "summary_v1",
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
                "usd": usd,
                "summary": text.strip(),
            }
        )
        write(path, rows)
    print(f"{model}: {sum(r['model'] == model for r in rows)} summaries saved")


# ---------- choosing claims ----------


def pick_claims(
    documents: list[dict[str, Any]], summaries: list[dict[str, Any]], total: int = CLAIMS
) -> list[dict[str, Any]]:
    """Half at random, half with the lowest word overlap.

    Good summaries contain few mistakes, so a purely random 200 might hold only a handful and
    tell us almost nothing about catching them. The low-overlap half finds more. It uses plain
    word matching, not my model, so it does not favour the claims my model finds easy.
    `drawn` records which half a claim came from, so the random half can be reported alone.
    """
    text = {d["doc_id"]: d["excerpt"] for d in documents[:LABELLED_DOCUMENTS]}
    pool = []
    for s in summaries:
        if s["doc_id"] in text:
            for a, b in claim_spans(s["summary"]):
                claim = s["summary"][a:b]
                pool.append(
                    {
                        "id": "sg:" + fingerprint(s["doc_id"] + s["model"] + claim)[:12],
                        "doc_id": s["doc_id"],
                        "model": s["model"],
                        "claim": claim,
                        "context": s["summary"],
                    }
                )
    pool = list({p["id"]: p for p in pool}.values())
    pool.sort(key=lambda p: p["id"])
    picked = [dict(p, drawn="random") for p in pool[: total // 2]]
    rest = sorted(pool[total // 2 :], key=lambda p: overlap(p["claim"], text[p["doc_id"]]))
    picked += [dict(p, drawn="low_overlap") for p in rest[: total - len(picked)]]
    random.Random(0).shuffle(picked)
    return picked


def choose_claims() -> None:
    summaries = read(FOLDER / "summaries.jsonl")
    if not summaries:
        raise SystemExit("No summaries yet. Run the summarise step first (needs GEMINI_API_KEY).")
    if (FOLDER / "claims.jsonl").exists():
        raise SystemExit("claims.jsonl exists. Changing it would orphan labels, so it is kept.")
    rows = pick_claims(read(FOLDER / "documents.jsonl"), summaries)
    write(FOLDER / "claims.jsonl", rows)
    print(len(rows), Counter(r["model"] for r in rows), Counter(r["drawn"] for r in rows))


# ---------- labelling page ----------


def make_page(who: str, demo: bool = False) -> Path:
    """One HTML file that works offline. It never contains the name of the model."""
    if demo:
        from . import data

        items = [
            {"id": e.id, "title": "Practice example", "source": e.source, "claim": e.claim,
             "context": e.claim} for e in data.load("fixture_ragtruth")[::5]
        ]  # fmt: skip
    else:
        docs = {d["doc_id"]: d for d in read(FOLDER / "documents.jsonl")}
        claims = read(FOLDER / "claims.jsonl")
        if not claims:
            raise SystemExit("No claims yet. Use --demo to try the page with practice examples.")
        if who != "ethan":
            claims = claims[:SHARED_CLAIMS]
        order = list(docs)  # same document together, so nobody has to re-read it
        claims.sort(key=lambda c: order.index(c["doc_id"]))
        items = [
            {"id": c["id"], "title": docs[c["doc_id"]]["title"], "source": docs[c["doc_id"]]["excerpt"],
             "claim": c["claim"], "context": c["context"]} for c in claims
        ]  # fmt: skip
    payload = json.dumps({"who": who, "demo": demo, "items": items}, ensure_ascii=False)
    template = (Path(__file__).parent / "label_page.html").read_text()
    out = ROOT / "store" / f"label-{'demo' if demo else who}.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(template.replace("__DATA__", payload.replace("<", "\\u003c")))
    print(f"Open {out} in a browser.")
    if not demo:
        print(f"When done, save the downloaded file as sg_health/labels/{who}.json")
    return out


# ---------- agreement ----------


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement beyond luck. 0 = no better than chance, 1 = perfect."""
    n = len(a)
    seen = sum(x == y for x, y in zip(a, b, strict=True)) / n
    by_luck = sum(a.count(k) * b.count(k) for k in set(a) | set(b)) / n**2
    return 1.0 if by_luck == 1 else (seen - by_luck) / (1 - by_luck)


def agreement(first: dict[str, str], second: dict[str, str]) -> dict[str, Any]:
    shared = sorted(first.keys() & second.keys())
    a, b = [first[i] for i in shared], [second[i] for i in shared]
    rng = random.Random(0)
    draws = []
    for _ in range(2000):
        pick = [rng.randrange(len(shared)) for _ in shared]
        draws.append(cohen_kappa([a[i] for i in pick], [b[i] for i in pick]))
    draws.sort()
    return {
        "claims_both_labelled": len(shared),
        "same_label": round(sum(x == y for x, y in zip(a, b, strict=True)) / len(shared), 4),
        "kappa": round(cohen_kappa(a, b), 4),
        "kappa_low": round(draws[50], 4),
        "kappa_high": round(draws[1949], 4),
        "disagreements": [i for i, x, y in zip(shared, a, b, strict=True) if x != y],
    }


def load_labels(who: str) -> dict[str, str]:
    path = FOLDER / "labels" / f"{who}.json"
    if not path.exists():
        return {}
    saved = json.loads(path.read_text())
    if saved.get("demo"):
        raise ValueError(f"{path} holds practice labels, not real ones")
    labels = {r["id"]: r["label"] for r in saved["labels"]}
    if bad := set(labels.values()) - set(LABELS):
        raise ValueError(f"unknown labels in {path}: {bad}")
    return labels


def report_agreement() -> None:
    first, second = load_labels("ethan"), load_labels("friend")
    if not first or not second:
        raise SystemExit("Needs sg_health/labels/ethan.json and sg_health/labels/friend.json")
    result = agreement(first, second)
    (RESULTS / "agreement.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("GATE", "passed" if result["kappa"] >= 0.6 else "FAILED: improve docs/LABELS.md, redo")


def load_examples() -> list[Example]:
    """Ethan's labels, overridden by labels/agreed.json once disagreements are talked through."""
    labels = {**load_labels("ethan"), **load_labels("agreed")}
    docs = {d["doc_id"]: d["excerpt"] for d in read(FOLDER / "documents.jsonl")}
    return [
        Example(c["id"], "sg_health", c["doc_id"], docs[c["doc_id"]], c["claim"],
                labels[c["id"]], c["drawn"])
        for c in read(FOLDER / "claims.jsonl") if c["id"] in labels
    ]  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["documents", "summarise", "claims", "page", "agreement"])
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--who", default="ethan", choices=["ethan", "friend"])
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.step == "documents":
        fetch_documents()
    elif args.step == "summarise":
        summarise(args.model)
    elif args.step == "claims":
        choose_claims()
    elif args.step == "page":
        make_page(args.who, args.demo)
    else:
        report_agreement()


if __name__ == "__main__":
    main()
