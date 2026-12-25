import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main
from api.limits import DailyBudget, RateLimit
from claimcheck.cascade import DIAL, recommend, replay, sureness
from claimcheck.engine import check
from claimcheck.methods import WordOverlap
from claimcheck.schema import Prediction

SOURCE = (
    "The Eastside clinic opened in March 2019. It has 40 beds and treats adults only. "
    "Dr. Tan leads the clinic. Parking is free on weekends."
)
TEXT = (
    "Summary:\n- The Eastside clinic opened in March 2019.\n- Its rooftop cafe won several awards."
)


def rows(n, right):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        good = i % 2 == 0
        p = 0.9 if (rng.random() < right) == good else 0.1
        out.append({"id": str(i), "doc": str(i // 4), "gold": "supported" if good else "not_found",
                    "p_supported": p if rng.random() < 0.7 else 0.5 + (p - 0.5) / 4, "cost_usd": 0.001})  # fmt: skip
    return out


def test_dial_ends_match_each_model_alone_and_cost_only_rises():
    small, large = rows(400, 0.7), rows(400, 0.95)
    waits = {r["id"]: 900.0 for r in large}
    points = replay(small, large, 0.5, 0.5, np.array([50.0]), 1e-5, waits)
    assert points[0]["share_sent"] == 0 and points[-1]["share_sent"] == 1
    assert points[-1]["balanced_accuracy"]["value"] > points[0]["balanced_accuracy"]["value"]
    costs = [p["usd_per_1000_claims"] for p in points]
    assert costs == sorted(costs) and costs[-1] == pytest.approx(1.0, rel=0.01)
    assert points[0]["typical_ms"] == 50 and points[-1]["typical_ms"] == 950


def test_recommend_takes_the_cheapest_good_setting():
    points = [{"balanced_accuracy": {"value": min(0.7 + d, 0.8)}} for d in DIAL]
    assert recommend([points]) == 0.1


def test_sureness_is_zero_at_the_cut_off_and_one_at_the_ends():
    assert sureness(np.array([0.0, 0.8, 1.0]), 0.8).tolist() == [1.0, 0.0, 1.0]


def test_check_finds_claims_and_evidence():
    found = check(SOURCE, TEXT, WordOverlap(), 0.6)
    assert [c.label for c in found] == ["supported", "not_found"]
    first = found[0]
    assert TEXT[first.start : first.end] == "The Eastside clinic opened in March 2019."
    assert SOURCE[first.evidence_start : first.evidence_end] == (
        "The Eastside clinic opened in March 2019."
    )
    assert found[1].evidence_start is None


def test_only_unsure_claims_reach_the_large_model():
    asked = []

    def large(source, claim):
        asked.append(claim)
        return Prediction(0.05, 0.9)

    found = check(SOURCE, TEXT, WordOverlap(), 0.6, dial=0.5, ask_large=large)
    assert "The Eastside clinic opened in March 2019." not in asked
    assert found[0].checked_by == "word_overlap"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "MODEL", "claimcheck-missing")
    monkeypatch.setattr(main, "per_visitor", RateLimit(3))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with TestClient(main.app) as c:
        yield c


def test_api_says_when_it_uses_the_stand_in(client):
    reply = client.post("/check", json={"source": SOURCE, "text": TEXT}).json()
    assert reply["stand_in"] is True and len(reply["claims"]) == 2
    assert client.get("/health").json()["large_model_available"] is False


def test_large_model_stays_off_at_zero_budget(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(main, "budget", DailyBudget(0.0, main.STORE / "unused.json"))
    monkeypatch.setattr(main, "ask_large", lambda *_: pytest.fail("a large model was called"))
    monkeypatch.setitem(main.state, "dial", 1.0)
    reply = client.post("/check", json={"source": SOURCE, "text": TEXT, "use_large_model": True})
    assert reply.status_code == 200
    assert client.get("/health").json()["large_model_available"] is False


def test_api_limits_size_without_repeating_the_input(client):
    reply = client.post("/check", json={"source": "secret words " * 5000, "text": TEXT})
    assert reply.status_code == 422 and "secret" not in reply.text


def test_api_limits_rate_and_ignores_faked_addresses(client):
    codes = [
        client.post(
            "/check", json={"source": SOURCE, "text": TEXT},
            headers={"x-forwarded-for": f"1.2.3.{i}, 9.9.9.9"},
        ).status_code
        for i in range(4)
    ]  # fmt: skip
    assert codes == [200, 200, 200, 429]


def test_rate_limit_forgets_old_requests():
    limit = RateLimit(1, window=60)
    assert limit.allow("a", 0) and not limit.allow("a", 30) and limit.allow("a", 61)


def test_daily_budget_survives_a_restart_and_never_goes_over(tmp_path):
    path = tmp_path / "spend.json"
    first = DailyBudget(1.0, path)
    assert first.reserve(0.6) and not first.reserve(0.6)
    first.correct(0.6, 0.2)
    second = DailyBudget(1.0, path)
    assert second.left() == pytest.approx(0.8)
    path.write_text("broken")
    assert not DailyBudget(1.0, path).reserve(0.01)
    path.write_text(json.dumps({"day": "2020-01-01", "usd": 1.0}))
    assert DailyBudget(1.0, path).reserve(0.5)
