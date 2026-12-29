import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from podium import firstday


def test_offer_sits_above_the_bid():
    assert firstday.offer_price(0.10, 0.30) == 0.23
    assert firstday.offer_price(0.60, 0.62) == 0.61


def test_offers_fill_only_when_a_buyer_pays_more_and_respect_the_limits():
    marks = [[1, 0.10, 0.30]]  # offer 23c, live from minute 10 to 20
    fee = firstday.taker_fee(0.23, firstday.MAKER_RATE)
    assert firstday.rest(marks, [[300, 0.9, 9], [700, 0.23, 9], [1300, 0.9, 9]], False) == (0, 0)
    assert firstday.rest(marks, [[700, 0.30, 9]], False) == pytest.approx((5 * (0.23 - fee), 5))
    profit, held = firstday.rest(marks, [[700 + i, 0.30, 9] for i in range(9)], True)
    assert held == 25 and profit == pytest.approx(25 * (0.23 - 1 - fee))


def test_selling_now_needs_a_rich_bid_and_a_tight_market():
    assert firstday.sell_now([[1, 0.10, 0.12], [2, 0.40, 0.60]], False) is None
    assert firstday.sell_now([[1, 0.50, 0.52]], True) == pytest.approx(0.5 - 1 - 0.07 * 0.25)


def test_forward_ledger_never_rewrites_a_scored_title():
    path = Path(__file__).parents[1] / "scripts" / "netflix_forward.py"
    spec = importlib.util.spec_from_file_location("netflix_forward", path)
    forward = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(forward)
    first = forward.update(pd.DataFrame(), pd.DataFrame({"ticker": ["a"], "profit": [1.0]}))
    second = forward.update(first, pd.DataFrame({"ticker": ["a", "b"], "profit": [9.0, 2.0]}))
    assert second.to_numpy().tolist() == [["a", 1.0], ["b", 2.0]]


def test_an_event_nobody_listed_won_still_counts():
    table = pd.DataFrame([("won", "yes"), ("won", "no"), ("unlisted", "no"), ("unlisted", "no"), ("two", "yes"),
                          ("two", "yes"), ("void", "scalar"), ("void", "no"), ("waiting", "no"), ("waiting", "")],
                         columns=["event", "result"])
    assert firstday.finished(table) == {"won", "unlisted"}
