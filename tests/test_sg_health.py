import json
import xml.etree.ElementTree as ET

import pytest
from sklearn.metrics import cohen_kappa_score

from claimcheck import sg_health


def test_kappa_matches_scikit_learn():
    a = ["supported"] * 30 + ["not_found"] * 20 + ["contradicted"] * 10
    b = ["supported"] * 25 + ["not_found"] * 22 + ["contradicted"] * 13
    assert sg_health.cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))


def test_claims_are_half_random_half_low_overlap_and_unique():
    docs = [{"doc_id": f"d{i}", "excerpt": "Ana leads a ward with forty beds."} for i in range(30)]
    text = " ".join(f"Ana leads ward number {n} with forty beds." for n in range(6))
    summaries = [
        {"doc_id": d["doc_id"], "model": m, "summary": text + f" It opened in {m}19 there."}
        for d in docs
        for m in ("a", "b")
    ]
    rows = sg_health.pick_claims(docs, summaries, total=100)
    assert len({r["id"] for r in rows}) == 100
    assert sum(r["drawn"] == "random" for r in rows) == 50
    assert {r["doc_id"] for r in rows} <= {f"d{i}" for i in range(25)}


def test_labelling_page_never_names_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(sg_health, "FOLDER", tmp_path)
    monkeypatch.setattr(sg_health, "ROOT", tmp_path)
    sg_health.write(
        tmp_path / "documents.jsonl", [{"doc_id": "d", "title": "T", "excerpt": "S </script>"}]
    )
    sg_health.write(
        tmp_path / "claims.jsonl",
        [{"id": "x", "doc_id": "d", "model": "secret-model", "claim": "C", "context": "C", "drawn": "random"}],
    )  # fmt: skip
    page = sg_health.make_page("ethan").read_text()
    assert "secret-model" not in page and "random" not in page and "low_overlap" not in page
    assert "S </script>" not in page  # source text cannot break out of the page
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "ethan.json").write_text(
        json.dumps({"labels": [{"id": "x", "label": "supported"}]})
    )
    assert sg_health.load_examples()[0].subset == "random"


def test_excerpt_drops_citation_marks():
    xml = (
        "<article><front><abstract><p>Rates fell [<xref>1</xref>, <xref>2</xref>] by 5%.</p>"
        "</abstract></front><body><sec><p>More.</p></sec></body></article>"
    )
    assert sg_health.excerpt(ET.fromstring(xml)) == "Rates fell by 5%.\nMore."
