"""Runs the whole train, save, export and predict path on a tiny random model (CPU, seconds)."""

import json

import numpy as np
import pytest

from claimcheck import data, train
from claimcheck.model import Encoder, OnnxBackend, SmallModel, TorchBackend

pytest.importorskip("torch")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import AutoTokenizer, ModernBertConfig, ModernBertForSequenceClassification

    folder = tmp_path_factory.mktemp("tiny")
    tokenizer = AutoTokenizer.from_pretrained(train.BASE_MODEL)
    tokenizer.save_pretrained(folder)
    config = ModernBertConfig(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=2, num_labels=3, pad_token_id=tokenizer.pad_token_id,
    )  # fmt: skip
    ModernBertForSequenceClassification(config).save_pretrained(folder)
    return folder


@pytest.fixture(scope="module")
def trained(tiny, tmp_path_factory):
    rows = data.load("fixture_vitaminc") + data.load("fixture_ragtruth")
    out = tmp_path_factory.mktemp("models")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "training_set", lambda cfg: rows)
        cfg = train.Config(base=str(tiny), epochs=1, checks=1, batch=8, micro_tokens=2048)
        report = train.train(cfg, out, {"a": rows[:60], "b": rows[60:]})
    return out / cfg.name, report


def test_training_writes_a_calibrated_model(trained):
    folder, report = trained
    assert report["history"] and 0 <= report["best_validation"] <= 1
    assert json.loads((folder / "calibration.json").read_text())["temperature"] > 0


def test_onnx_matches_pytorch_for_any_shape(trained):
    from claimcheck.export import export

    folder, _ = trained
    assert export(folder)["largest_difference_onnx"] < 0.01
    ids = np.random.default_rng(1).integers(5, 900, (1, 333))
    mask = np.ones_like(ids)
    a, b = TorchBackend(folder)(ids, mask), OnnxBackend(folder / "model.onnx")(ids, mask)
    assert np.abs(a - b).max() < 0.01


def test_long_sources_are_windowed_and_order_is_kept(trained):
    folder, _ = trained
    encoder = Encoder(folder, max_tokens=128)
    source = " ".join(f"Ward {i} has {i * 3} beds." for i in range(200))
    windows = encoder.windows("Ward 7 has 21 beds.", source)
    assert len(windows) > 5
    assert all(len(encoder.pair("Ward 7 has 21 beds.", w)) <= 128 for w in windows)
    checker = SmallModel("t", folder, TorchBackend(folder), batch_size=4)
    rows = data.load("fixture_ragtruth")[:9]
    together = [p.p_supported for p in checker.predict(rows)]
    alone = [checker.predict([r])[0].p_supported for r in rows]
    assert np.allclose(together, alone, atol=1e-3)


def test_micro_batches_keep_every_row():
    rows = [([1] * n, 0) for n in (5, 900, 40, 40, 700)]
    groups = train.micro_batches(rows, 1024)
    assert sum(len(g) for g in groups) == 5
    assert all(len(g[0][0]) * len(g) <= 1024 for g in groups)


def test_temperature_softens_an_overconfident_model():
    gold = np.array([0] * 70 + [1] * 30)
    logits = np.tile([6.0, 0.0, 0.0], (100, 1))
    assert train.fit_temperature(logits, gold) > 1
