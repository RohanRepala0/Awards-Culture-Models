import pytest

from podium.power import bets_needed, smallest_edge


def test_power_round_trip():
    needed = bets_needed(0.03, price=0.86)
    assert smallest_edge(needed, price=0.86) == pytest.approx(0.03, abs=1e-4)


def test_more_bets_reveal_smaller_edges():
    assert smallest_edge(400) == pytest.approx(smallest_edge(100) / 2)
    assert bets_needed(0.05) == 785  # 0.25 * (1.96 + 0.8416)^2 / 0.05^2
