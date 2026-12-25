"""Kalshi public market data. No key is needed to read."""

from __future__ import annotations

import pandas as pd

from ..contests import KALSHI_SERIES, KALSHI_SHOWS, from_kalshi, from_kalshi_show, is_placeholder
from ..fees import KALSHI_RATE
from ..http import FetchError, fetch_json
from .base import MarketSource, price

API = "https://external-api-read.kalshi.com/trade-api/v2"


class Kalshi(MarketSource):
    """Live quotes for the series in the registry."""

    name = "kalshi"

    def __init__(self) -> None:
        self.failed: list[str] = []

    def quotes(self, shows: list[str] | None = None) -> pd.DataFrame:
        rows: list[dict] = []
        self.failed = []
        wanted = {series: show for series, (show, _, _) in KALSHI_SERIES.items()} | KALSHI_SHOWS
        for series, show in wanted.items():
            if shows and show not in shows:
                continue
            try:
                events = fetch_json(
                    f"{API}/events?series_ticker={series}&status=open&with_nested_markets=true&limit=100"
                )["events"]
            except FetchError:
                self.failed.append(series)
                continue
            for event in events:
                rows.extend(parse_event(event))
        return self.frame(rows)


def parse_event(event: dict) -> list[dict]:
    """Return the quote rows of one event."""
    contest = from_kalshi(event["event_ticker"]) or from_kalshi_show(event["event_ticker"], event.get("title", ""))
    if contest is None or not event.get("mutually_exclusive"):
        return []
    rows = []
    for market in event.get("markets") or []:
        if market["status"] != "active" or is_placeholder(market["yes_sub_title"]):
            continue
        rows.append({
            "venue": "kalshi",
            "contest": contest,
            "candidate": market["yes_sub_title"],
            "market_id": market["ticker"],
            "bid": price(market["yes_bid_dollars"]),
            "ask": price(market["yes_ask_dollars"]),
            "bid_size": float(market.get("yes_bid_size_fp") or 0),
            "ask_size": float(market.get("yes_ask_size_fp") or 0),
            "fee_rate": KALSHI_RATE,
            "volume": float(market.get("volume_fp") or 0),
            "rules": f"{market.get('rules_primary', '')} {market.get('rules_secondary', '')}".strip(),
        })
    return rows
