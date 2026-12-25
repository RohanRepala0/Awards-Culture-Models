"""Kalshi's Liquidity Incentive Program: what share of a market's reward a resting order would earn.

Rules as published in November 2026: one snapshot a second. On each side, orders count from the best bid down until
the target size is reached. The reference price is where a fifth of the target has built up; each cent below it
multiplies an order's score by the discount factor. Each side is worth half. If either side misses the target, nobody
is paid.
"""

from __future__ import annotations

Side = dict[int, float]  # price in cents -> contracts resting


def parse_side(levels: list[list[str]] | None) -> Side:
    out: Side = {}
    for price, size in levels or []:
        cents = round(float(price) * 100)
        out[cents] = out.get(cents, 0.0) + float(size)
    return out


def side_score(book: Side, price: int = 0, size: float = 0, target: float = 1000, discount: float = 0.5):
    """Return (my share of this side's score, whether the side reaches the target without me)."""
    deep = sum(book.values()) >= target
    book = dict(book)
    if size:
        book[price] = book.get(price, 0.0) + size
    built, reference = 0.0, None
    total = mine = 0.0
    levels = sorted(book.items(), reverse=True)
    for level, resting in levels:
        built += resting
        if built >= target / 5:
            reference = level
            break
    if reference is None:
        return 0.0, deep
    built = 0.0
    for level, resting in levels:
        if built >= target:
            break
        weight = discount ** max(0, reference - level)
        total += weight * resting
        if level == price:
            mine += weight * size
        built += resting
    return (mine / total if total else 0.0), deep


def reward_share(yes: Side, no: Side, size: float, target: float = 1000, discount: float = 0.5) -> float:
    """Return the share of the reward earned by resting `size` contracts at the best bid on both sides."""
    if not yes or not no:
        return 0.0
    yes_share, yes_deep = side_score(yes, max(yes), size, target, discount)
    no_share, no_deep = side_score(no, max(no), size, target, discount)
    return (yes_share + no_share) / 2 if yes_deep and no_deep else 0.0
