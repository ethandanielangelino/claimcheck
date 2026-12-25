import json

from claimcheck.evaluate import run, score
from claimcheck.methods import AlwaysSupported, WordOverlap


def test_run_then_score(tmp_path):
    for method in (AlwaysSupported(), WordOverlap()):
        for name in ("fixture_vitaminc", "fixture_ragtruth"):
            run(method, name, None, tmp_path)
    summary = score(tmp_path)
    always = summary["methods"]["always_supported"]["datasets"]
    assert all(d["balanced_accuracy"]["value"] == 0.5 for d in always.values())
    overlap = summary["methods"]["word_overlap"]["datasets"]
    assert overlap["fixture_ragtruth"]["auroc"] > 0.5
    saved = (tmp_path / "predictions/word_overlap/fixture_vitaminc.jsonl").read_text()
    assert set(json.loads(saved.splitlines()[0])) == {
        "id", "doc", "part", "gold", "p_supported", "p_contradicted",
    }  # fmt: skip
