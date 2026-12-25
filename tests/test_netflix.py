import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("netflix", Path(__file__).parents[1] / "scripts" / "netflix_study.py")
netflix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(netflix)


def test_offer_sits_above_the_bid():
    assert netflix.offer_price(0.10, 0.30) == 0.23
    assert netflix.offer_price(0.60, 0.62) == 0.61


def test_offers_fill_only_when_a_buyer_pays_more_and_respect_the_limits():
    marks = [[1, 0.10, 0.30]]  # offer 23c, live from minute 10 to 20
    fee = netflix.taker_fee(0.23, netflix.MAKER_RATE)
    assert netflix.rest(marks, [[300, 0.9, 9], [700, 0.23, 9], [1300, 0.9, 9]], False) == (0, 0)
    assert netflix.rest(marks, [[700, 0.30, 9]], False) == pytest.approx((5 * (0.23 - fee), 5))
    profit, held = netflix.rest(marks, [[700 + i, 0.30, 9] for i in range(9)], True)
    assert held == 25 and profit == pytest.approx(25 * (0.23 - 1 - fee))


def test_selling_now_needs_a_rich_bid_and_a_tight_market():
    assert netflix.sell_now([[1, 0.10, 0.12], [2, 0.40, 0.60]], False) is None
    assert netflix.sell_now([[1, 0.50, 0.52]], True) == pytest.approx(0.5 - 1 - 0.07 * 0.25)
