"""Could this test have found the edge at all? Work it out before fetching a single price."""

from __future__ import annotations

from math import ceil, sqrt

from scipy.stats import norm

CONFIDENCE, POWER = 0.95, 0.80


def _reach(confidence: float, power: float) -> float:
    return float(norm.ppf(0.5 + confidence / 2) + norm.ppf(power))


def smallest_edge(bets: int, price: float = 0.5, confidence: float = CONFIDENCE, power: float = POWER) -> float:
    """Return the smallest edge, per $1 contract held to settlement, that this many independent bets would reveal.

    Bets that win and lose together count as fewer: pass the number of independent groups when in doubt.
    """
    return _reach(confidence, power) * sqrt(price * (1 - price) / bets)


def bets_needed(edge: float, price: float = 0.5, confidence: float = CONFIDENCE, power: float = POWER) -> int:
    """Return how many independent bets it takes to reveal an edge of this size."""
    return ceil(price * (1 - price) * (_reach(confidence, power) / edge) ** 2)
