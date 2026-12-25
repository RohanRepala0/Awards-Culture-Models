from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from podium import api
from podium.backtest import backtest, cluster_interval, exact_p_value
from podium.favorites import STRATEGY, entry_window, open_shows, report, select
from podium.fees import taker_fee
from podium.models import ClassifierBettor, LogitBettor, MarketBettor
from podium.paper import Ledger
from podium.scan import align, hedged_pairs, value_bets
from podium.tape import add_results


def synthetic(nights=40, contests=10, exponent=1.0, seed=0):
    """Contests whose winners are drawn from the prices raised to `exponent`."""
    rng, rows = np.random.default_rng(seed), []
    for night in range(nights):
        for c in range(contests):
            prices = rng.dirichlet([0.6] * 5).clip(0.005)
            prices /= prices.sum()
            true = prices**exponent / (prices**exponent).sum()
            winner = rng.choice(5, p=true)
            rows += [{
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=night), "contest": f"s/{c}/{night}",
                "candidate": f"c{i}", "price": prices[i], "fee_rate": 0.01, "won": int(i == winner),
            } for i in range(5)]
    return pd.DataFrame(rows)


def test_fee_matches_published_tables():
    assert round(100 * taker_fee(0.5, 0.05), 2) == 1.25  # Polymarket sports, 100 shares
    assert round(100 * taker_fee(0.5, 0.01), 2) == 0.25  # Polymarket culture
    assert round(100 * taker_fee(0.3, 0.06), 2) == 1.26  # Novig futures, 10,000 one-cent contracts


@pytest.mark.parametrize("bettor", [MarketBettor(), LogitBettor(), ClassifierBettor(LogisticRegression())])
def test_probabilities_sum_to_one(bettor):
    data = synthetic(5)
    probability = bettor.fit(data, data["won"]).predict_proba(data)
    assert np.allclose(pd.Series(probability).groupby(data["contest"]).sum(), 1)


def test_logit_recovers_a_planted_bias():
    data = synthetic(150, exponent=1.5)
    assert LogitBettor().fit(data, data["won"]).coef_[0] == pytest.approx(1.5, abs=0.15)


def test_backtest_finds_a_planted_edge_and_no_phantom_one():
    planted = backtest(LogitBettor(), synthetic(80, exponent=1.6, seed=1)).summary
    fair = backtest(LogitBettor(), synthetic(80, exponent=1.0, seed=1)).summary
    assert planted["log_loss_gain_ci"][0] > 0
    assert fair["log_loss_gain_ci"][0] <= 0
    assert fair["bets"] < planted["bets"] / 3


def test_backtest_trains_only_on_the_past():
    seen = []

    class Spy(MarketBettor):
        def _fit(self, X, y):
            seen.append(X["date"].max())

    data = synthetic(8)
    backtest(Spy(), data)
    assert seen == sorted(data["date"].unique())[4:-1]


def test_one_bet_per_contest():
    data = pd.DataFrame({"contest": ["a"] * 3, "candidate": list("xyz"), "price": [0.4, 0.4, 0.2], "won": [1, 0, 0]})
    bets = MarketBettor(min_edge=0.01).fit(data, data["won"]).bet(
        data, pd.DataFrame({"ask": [0.1, 0.1, 0.1], "fee_rate": 0.0})
    )
    assert len(bets) == 1 and bets["stake"].iloc[0] <= 0.02


def test_fit_rejects_contests_without_one_winner():
    data = pd.DataFrame({"contest": ["a", "a"], "price": [0.5, 0.5]})
    with pytest.raises(ValueError, match="exactly one winner"):
        MarketBettor().fit(data, pd.Series([1, 1]))


def test_exact_p_value():
    assert exact_p_value(np.full(10, 0.5), 5) == 1.0
    assert exact_p_value(np.full(10, 0.5), 10) == pytest.approx(2 / 1024)
    low, high = cluster_interval(np.array([1.0, -1.0, 1.0, -1.0]), np.ones(4))
    assert low < 0 < high


def quote(venue, bid, ask, candidate="A", fee=0.0, size=500.0):
    return {"venue": venue, "contest": "oscars/picture/2027", "candidate": candidate, "market_id": venue,
            "bid": bid, "ask": ask, "bid_size": size, "ask_size": size, "fee_rate": fee, "volume": 0, "rules": venue}


def test_value_uses_only_other_venues():
    bets = value_bets(align(pd.DataFrame([quote("kalshi", 0.38, 0.40), quote("polymarket", 0.49, 0.51)])))
    assert list(bets["venue"]) == ["kalshi"]
    assert bets["edge"].iloc[0] == pytest.approx(0.10)
    assert value_bets(align(pd.DataFrame([quote("kalshi", 0.38, 0.40)]))).empty


def test_hedged_pair_counts_fees():
    free = [quote("kalshi", 0.38, 0.40), quote("polymarket", 0.42, 0.44)]
    pairs = hedged_pairs(align(pd.DataFrame(free)))
    assert len(pairs) == 1 and pairs["profit"].iloc[0] == pytest.approx(0.02)
    assert (pairs["buy_yes"].iloc[0], pairs["buy_no"].iloc[0]) == ("kalshi", "polymarket")
    dear = [quote("kalshi", 0.38, 0.40, fee=0.07), quote("polymarket", 0.42, 0.44, fee=0.05)]
    assert hedged_pairs(align(pd.DataFrame(dear))).empty


def test_wide_book_is_not_a_fair_value():
    assert value_bets(align(pd.DataFrame([quote("kalshi", 0.38, 0.40), quote("polymarket", 0.30, 0.90)]))).empty


def test_ledger(tmp_path):
    ledger = Ledger(tmp_path / "ledger.csv")
    bets = value_bets(align(pd.DataFrame([quote("kalshi", 0.38, 0.40, size=10), quote("polymarket", 0.49, 0.51)])))
    assert ledger.place(bets, 1000)["contracts"].iloc[0] == 10  # capped by what is on offer
    assert ledger.place(bets, 1000).empty  # the same bet is never placed twice
    settled = ledger.settle("oscars/picture/2027", "A")
    assert settled["profit"].iloc[0] == pytest.approx(6.0)
    assert ledger.settle("oscars/picture/2027", "A").empty


def test_shipped_data():
    for days in (1, 7, 30):
        data = api.load_history(days)
        assert data.groupby("contest")["won"].sum().eq(1).all()
        assert not data.duplicated(["contest", "candidate"]).any()
    nominees = api.load_nominees()
    assert nominees.groupby("contest")["won"].sum().eq(1).all()


def test_favorites_window():
    opens, closes = entry_window(date(2027, 1, 10))
    assert opens == datetime(2027, 1, 4, tzinfo=UTC)
    assert open_shows(opens)["golden-globes"] == "open"
    assert open_shows(closes)["golden-globes"] == "closed"
    assert open_shows(datetime(2026, 12, 25, tzinfo=UTC))["golden-globes"].startswith("opens 2027-01-04")


def test_favorites_selection():
    rows = pd.DataFrame([quote("kalshi", 0.80, 0.82), quote("polymarket", 0.80, 0.81)])
    bets = select(align(rows), read_ask=lambda _: (0.81, 40.0))
    assert len(bets) == 1 and bets["venue"].iloc[0] == "polymarket" and bets["ask_size"].iloc[0] == 40
    moved = select(align(rows), read_ask=lambda _: (0.95, 40.0))  # the book has run away from the listing
    assert list(moved["venue"]) == ["kalshi"]
    wide = pd.DataFrame([quote("kalshi", 0.70, 0.90)])
    assert select(align(wide)).empty


def test_strategies_are_scored_apart(tmp_path):
    ledger = Ledger(tmp_path / "ledger.csv")
    bets = select(align(pd.DataFrame([quote("kalshi", 0.80, 0.82)])))
    ledger.place(bets, 1000, strategy=STRATEGY)
    assert len(ledger.place(bets, 1000, strategy="consensus")) == 1
    assert report(ledger.read()) == {"settled": 0}
    ledger.settle("oscars/picture/2027", "A")
    assert report(ledger.read())["settled"] == 1


def test_tape_signs():
    time = pd.to_datetime(["2026-01-01T00:00Z", "2026-01-01T02:00Z"])
    trades = pd.DataFrame({
        "contest": "c", "market": "m", "phase": "before", "time": time, "yes_price": [0.60, 0.70],
        "contracts": 1.0, "taker_yes": [True, False], "yes_won": True,
    })
    out = add_results(trades)
    assert out["maker_settle"].round(6).tolist() == [-0.40, 0.30]  # sold YES at 60, then bought YES at 70
    assert out["maker_markout"].iloc[0] == pytest.approx(-0.10) and np.isnan(out["maker_markout"].iloc[1])
    assert out["taker_net"].iloc[1] == pytest.approx(-0.30 - 0.07 * 0.3 * 0.7)
