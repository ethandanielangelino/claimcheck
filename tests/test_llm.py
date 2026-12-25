import pytest

from claimcheck import data
from claimcheck.llm import GeminiJudge, price
from claimcheck.schema import NOT_FOUND


def fake(calls):
    def transport(model, system, user):
        calls.append(user)
        return {"label": NOT_FOUND, "confidence": 0.8}, 1000, 200

    return transport


def test_answers_are_never_paid_for_twice(tmp_path):
    calls: list[str] = []
    rows = data.load("fixture_vitaminc")[:10]
    for _ in range(2):
        judge = GeminiJudge("gemini-3.5-flash-lite", cache_dir=tmp_path, transport=fake(calls))
        predictions = judge.predict(rows)
    assert len(calls) == 10
    assert predictions[0].label() == NOT_FOUND
    assert predictions[0].cost_usd == pytest.approx((1000 * 0.3 + 200 * 2.5) / 1e6)
    assert rows[0].source not in judge.path.read_text()


def test_many_calls_need_approval_and_nothing_is_sent(tmp_path, monkeypatch):
    monkeypatch.setattr("claimcheck.llm.FREE_CALLS", 5)
    calls: list[str] = []
    judge = GeminiJudge("gemini-3.8-flash", cache_dir=tmp_path, transport=fake(calls))
    with pytest.raises(SystemExit):
        judge.predict(data.load("fixture_vitaminc")[:10])
    assert not calls


def test_spending_limit_stops_the_run(tmp_path):
    calls: list[str] = []
    judge = GeminiJudge("gemini-3.8-flash", True, tmp_path, fake(calls), spend_limit=0.000001)
    with pytest.raises(SystemExit):
        judge.predict(data.load("fixture_vitaminc")[:10])
    assert not calls


def test_announced_price_rise_is_built_in():
    from datetime import date

    assert price("gemini-3.8-flash", date(2026, 12, 31)) == (0.75, 3.75)
    assert price("gemini-3.8-flash", date(2027, 1, 1)) == (1.5, 7.5)
