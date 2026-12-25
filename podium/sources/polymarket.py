"""Polymarket public market data: live quotes and settled price history. No key is needed to read."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from ..contests import from_polymarket, is_placeholder
from ..http import fetch_json
from .base import MarketSource, price

CLOB = "https://clob.polymarket.com"
GAMMA = "https://gamma-api.polymarket.com"
HISTORY = "https://data-api.polymarket.com/v2/prices-history"
TAGS = {
    "oscars": ["oscars"],
    "golden-globes": ["golden-globes"],
    "critics-choice": ["awards"],
    "sag": ["awards"],
    "bafta": ["awards"],
    "grammys": ["grammys"],
    "emmys": ["emmys"],
    "nfl-draft": ["nfl-draft"],
    "nba-draft": ["nba-draft"],
    "nfl": ["awards", "mvp"],
    "nba": ["awards", "mvp"],
    "heisman": ["awards", "heisman"],
}
PAGE = 100


def award_year(event: dict) -> int | None:
    """Return the year the award is handed out. Titles and slugs are unreliable, so the end date decides."""
    stamp = event.get("endDate") or event.get("closedTime")
    return int(stamp[:4]) if stamp else None


def list_events(tag: str, closed: bool) -> list[dict]:
    """Return every event under a tag."""
    events: list[dict] = []
    while True:
        page = fetch_json(
            f"{GAMMA}/events?limit={PAGE}&offset={len(events)}&closed={str(closed).lower()}&tag_slug={tag}"
        )
        events.extend(page)
        if len(page) < PAGE:
            return events


def list_awards(shows: list[str] | None, closed: bool) -> dict[str, dict]:
    """Return `{contest: event}` for the single-winner awards. Duplicate listings keep the most traded one."""
    tags = sorted({tag for show, tags in TAGS.items() if not shows or show in shows for tag in tags})
    found: dict[str, dict] = {}
    for tag in tags:
        for event in list_events(tag, closed):
            contest = from_polymarket(event["title"], award_year(event))
            if contest is None or not event.get("negRisk"):
                continue
            if shows and contest.split("/")[0] not in shows:
                continue
            if float(event.get("volume") or 0) >= float(found.get(contest, {}).get("volume") or 0):
                found[contest] = event
    return found


def parse_event(contest: str, event: dict) -> list[dict]:
    """Return the quote rows of one event."""
    rows = []
    for market in event["markets"]:
        name = (market.get("groupItemTitle") or "").strip()
        # Unnamed slots ("Film X") exist on the exchange but are inactive.
        if not market.get("active") or market.get("closed") or is_placeholder(name):
            continue
        fees = market.get("feeSchedule") or {}
        rows.append({
            "venue": "polymarket",
            "contest": contest,
            "candidate": name,
            "market_id": market["conditionId"],
            "bid": price(market.get("bestBid")),
            "ask": price(market.get("bestAsk")),
            "bid_size": float("nan"),  # the listing carries no sizes; read the book before trading
            "ask_size": float("nan"),
            "fee_rate": float(fees.get("rate") or 0.0) if market.get("feesEnabled") else 0.0,
            "volume": float(market.get("volume") or 0),
            "rules": market.get("description") or "",
        })
    return rows


class Polymarket(MarketSource):
    """Live quotes for single-winner award events."""

    name = "polymarket"

    def quotes(self, shows: list[str] | None = None) -> pd.DataFrame:
        rows: list[dict] = []
        for contest, event in list_awards(shows, closed=False).items():
            rows.extend(parse_event(contest, event))
        return self.frame(rows)


def best_ask(condition_id: str) -> tuple[float, float]:
    """Return the live best YES ask and the contracts offered there, or NaN and 0 when nobody is selling."""
    tokens = fetch_json(f"{CLOB}/markets/{condition_id}")["tokens"]
    yes = next(t["token_id"] for t in tokens if t["outcome"].lower() == "yes")
    asks = [(float(a["price"]), float(a["size"])) for a in fetch_json(f"{CLOB}/book?token_id={yes}")["asks"]]
    if not asks:
        return float("nan"), 0.0
    top = min(price for price, _ in asks)
    return top, sum(size for price, size in asks if price == top)


def settled_winner(market: dict) -> bool | None:
    """Return whether a settled market paid YES, or `None` when it did not settle cleanly to 0 or 1."""
    prices = [float(p) for p in json.loads(market.get("outcomePrices") or "[]")]
    if prices == [1.0, 0.0]:
        return True
    return False if prices == [0.0, 1.0] else None


def price_history(market: dict) -> list[tuple[int, float]]:
    """Return a settled market's `(unix seconds, price)` history in 12-hour buckets, oldest first."""
    token = json.loads(market["clobTokenIds"])[0]
    points, cursor = [], ""
    while True:
        page = fetch_json(f"{HISTORY}?token_id={token}&interval=max{cursor}", cache=True)
        points += [(int(p["timestamp"]), float(p["price"])) for p in page.get("data", [])]
        following = page.get("next_cursor") or (page.get("pagination") or {}).get("next_cursor")
        if not following or not page.get("data"):
            return sorted(points)
        cursor = f"&cursor={following}"


def price_before(points: list[tuple[int, float]], moment: datetime, max_age_days: float = 7.0) -> float | None:
    """Return the last price observed at or before a moment, never one after it, or `None` when stale."""
    limit = moment.timestamp()
    past = [(t, p) for t, p in points if t <= limit]
    if not past or limit - past[-1][0] > max_age_days * 86400:
        return None
    return past[-1][1]
