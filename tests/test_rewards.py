import pytest

from podium.rewards import parse_side, reward_share, side_score


def test_share_is_by_size_at_the_best_price():
    assert side_score({40: 900}, 40, 100)[0] == pytest.approx(0.1)


def test_orders_below_the_reference_are_discounted():
    # 200 at 40c sets the reference; the 800 at 38c count a quarter each.
    share, deep = side_score({40: 100, 38: 2000}, 40, 100)
    assert deep
    assert share == pytest.approx(100 / (200 + 2000 / 4))


def test_nothing_is_paid_when_a_side_is_thin():
    assert reward_share({40: 5000}, {55: 500}, 100) == 0
    assert reward_share({}, {55: 5000}, 100) == 0


def test_levels_past_the_target_do_not_count():
    assert side_score({40: 1000, 39: 9000}, 40, 100)[0] == pytest.approx(100 / 1100)


def test_parse_side():
    assert parse_side([["0.4000", "10.00"], ["0.4100", "5.00"]]) == {40: 10, 41: 5}
    assert parse_side(None) == {}
