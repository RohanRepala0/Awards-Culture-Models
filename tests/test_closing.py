from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from podium.audit import DataFault, guard, guard_first_day
from podium.closing import closing_time, compare, last_mid, summarize


def candle(at, bid, ask):
    return {"end_period_ts": at, "yes_bid": {"close_dollars": str(bid)}, "yes_ask": {"close_dollars": str(ask)}}


LEDGER = pd.DataFrame({"contest": ["critics-choice/actress/2027", "critics-choice/director/2027"],
                       "candidate": ["A", "B"], "venue": "kalshi", "market_id": ["x", "y"],
                       "probability": [0.90, 0.86], "cost": [0.916, 0.878], "won": np.nan})


def test_final_price_is_the_last_quote_before_the_show_never_after():
    candles = [candle(100, 0.8, 0.9), candle(300, 0.1, 0.2), candle(200, 0.9, 0.94)]
    assert last_mid(candles, 250) == pytest.approx(0.92)
    assert last_mid(candles, 50) is None
    assert closing_time("critics-choice/actress/2027") == datetime(2027, 1, 3, 21, tzinfo=UTC)
    assert closing_time("nobody/actress/2027") is None


def test_nothing_is_read_before_the_show_and_missing_prices_stay_missing():
    def refuse(*_):
        raise AssertionError("read too early")

    early = compare(LEDGER, datetime(2027, 1, 3, 20, tzinfo=UTC), refuse)
    assert early["final"].isna().all() and "No final prices" in summarize(early)
    late = compare(LEDGER, datetime(2027, 1, 4, tzinfo=UTC), lambda v, m, t: 0.95 if m == "x" else None)
    assert late["moved_cents"].iloc[0] == pytest.approx(5)
    assert late["beyond_cost_cents"].iloc[0] == pytest.approx(3.4)
    assert late["note"].iloc[1] == "no quote found"
    assert "1 of 1 bets moved our way, +5.0c" in summarize(late)


ROWS = pd.DataFrame({"id": ["a", "b"], "event": ["e", "e"], "bid": [0.4, np.nan], "ask": [0.5, np.nan],
                     "won": [1.0, 0]})


@pytest.mark.parametrize(("change", "words"), [
    ({"id": ["a", "a"]}, "repeated"), ({"bid": [0.6, 0.1]}, "impossible"), ({"won": [1.0, np.nan]}, "neither"),
    ({"won": [1.0, 1.0]}, "more than one winner"),
])
def test_guard_stops_a_study_on_faulty_rows(change, words):
    guard(ROWS, ["id"], [("bid", "ask")], "won", "event")
    with pytest.raises(DataFault, match=words):
        guard(ROWS.assign(**change), ["id"], [("bid", "ask")], "won", "event")


@pytest.mark.parametrize("item", [
    {"marks": [[1, 0.6, 0.5]], "trades": []}, {"marks": [[1, 0.4, 0.5], [1, 0.4, 0.5]], "trades": []},
    {"marks": [], "trades": [[90000, 0.5, 1]]}, {"marks": [], "trades": [[5, 0.5, 0]]},
])
def test_first_day_guard_finds_impossible_quotes_and_trades(item):
    markets = pd.DataFrame({"ticker": ["t"], "event": ["e"], "result": ["yes"], "opened": pd.Timestamp("2026-01-01"),
                            "closed": pd.Timestamp("2026-01-05")})
    guard_first_day(markets, {"t": {"marks": [[1, 0.4, 0.5]], "trades": [[5, 0.5, 2]]}})
    with pytest.raises(DataFault):
        guard_first_day(markets, {"t": item})
    with pytest.raises(DataFault, match="no prices"):
        guard_first_day(markets, {})
