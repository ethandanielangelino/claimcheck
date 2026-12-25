import numpy as np
from sklearn.metrics import balanced_accuracy_score

from claimcheck import metrics


def test_matches_scikit_learn():
    rng = np.random.default_rng(1)
    gold, pred = rng.integers(0, 3, 500), rng.integers(0, 3, 500)
    docs = [str(i // 5) for i in range(500)]
    result, _ = metrics.balanced_accuracy(gold, pred, docs, 3)
    assert np.isclose(result.value, balanced_accuracy_score(gold, pred))
    assert result.low < result.value < result.high


def test_always_one_answer_scores_fifty():
    gold = np.array([1] * 90 + [0] * 10)
    result, _ = metrics.balanced_accuracy(
        gold, np.ones(100, dtype=int), [str(i) for i in range(100)], 2
    )
    assert result.value == 0.5


def test_range_is_wider_when_claims_in_a_document_fail_together():
    gold = np.array([0, 1] * 200)
    pred = gold.copy()
    pred[:80] = 1 - pred[:80]  # the first documents are wrong throughout
    grouped, _ = metrics.balanced_accuracy(gold, pred, [str(i // 20) for i in range(400)], 2)
    single, _ = metrics.balanced_accuracy(gold, pred, [str(i) for i in range(400)], 2)
    assert grouped.high - grouped.low > 2 * (single.high - single.low)


def test_best_threshold_separates_clean_scores():
    gold = np.array([0, 0, 1, 1])
    value, score = metrics.best_threshold([(gold, np.array([0.1, 0.2, 0.8, 0.9]))])
    assert score == 1.0 and 0.2 < value < 0.8


def test_calibration_error_is_zero_when_confidence_is_honest():
    correct = np.array([1.0] * 80 + [0.0] * 20)
    assert metrics.calibration_error(correct, np.full(100, 0.8), bins=1) < 1e-9
