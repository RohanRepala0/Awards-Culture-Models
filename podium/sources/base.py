"""What a market source must provide."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import pandas as pd

QUOTE_COLUMNS = [
    "venue", "contest", "candidate", "market_id", "bid", "ask", "bid_size", "ask_size", "fee_rate", "volume", "rules",
]


class MarketSource(ABC):
    """A venue that quotes single-winner contests.

    Prices are dollars per contract that pays $1, for the YES side. `bid` and `ask` are NaN when that side of the
    book is empty; an empty book is missing data, not a price of 0 or 1.
    """

    name: ClassVar[str]

    @abstractmethod
    def quotes(self, shows: list[str] | None = None) -> pd.DataFrame:
        """Return the live quotes, one row per candidate, with `QUOTE_COLUMNS`."""

    @staticmethod
    def frame(rows: list[dict]) -> pd.DataFrame:
        """Return rows as a quotes table."""
        return pd.DataFrame(rows, columns=QUOTE_COLUMNS)


def price(value) -> float:
    """Return a price, or NaN when it marks an empty side of the book."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if 0.0 < number < 1.0 else float("nan")
