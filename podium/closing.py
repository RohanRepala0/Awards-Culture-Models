"""Did the market move our way after each paper bet? Compare the price we paid with the last price before the show.

A handful of bets says little through wins and losses alone. If the market keeps moving toward our picks by show time,
the rule may be buying something cheap. It proves nothing by itself: prices drift for many reasons, bets on one show
move together, and a rise in the price is not a profit until it covers the spread and the fee. Reported beside the
results, never part of a rule or a pass mark.

The final price is fixed in advance as the last quote at or before 21:00 UTC on the show's date, before any of the
listed US ceremonies starts, or earlier for the shows in `EARLIER`. Kalshi gives a bid and an ask, so the middle is
used. Polymarket's history has one price.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from .contests import CEREMONIES, UPCOMING
from .http import FetchError, fetch_json
from .sources.kalshi import API
from .sources.polymarket import CLOB, HISTORY
from .tracking import TRACKED

CLOSE_HOUR = 21
EARLIER = {"bafta": 15, "grammys": 18}  # London; and most Grammys are handed out in the afternoon
LOOK_BACK = timedelta(days=7)  # Kalshi writes no candle for an hour in which nothing happened


def closing_time(contest: str) -> datetime | None:
    """Return the moment whose price counts as final, or `None` when the show's date is not known."""
    show, _, year = contest.split("/")
    day = (CEREMONIES | TRACKED | UPCOMING).get((show, int(year)))
    return None if day is None else datetime(day.year, day.month, day.day, EARLIER.get(show, CLOSE_HOUR), tzinfo=UTC)


def last_mid(candles: list[dict], limit: float) -> float | None:
    """Return the middle of the last hourly quote at or before a moment, never one after it."""
    for candle in sorted(candles, key=lambda c: -c["end_period_ts"]):
        if candle["end_period_ts"] <= limit:
            sides = [candle[side].get("close_dollars", candle[side].get("close")) for side in ("yes_bid", "yes_ask")]
            return None if None in sides else (float(sides[0]) + float(sides[1])) / 2
    return None


def fetch_mid(venue: str, market_id: str, moment: datetime) -> float | None:
    """Return a market's price at a moment, or `None` when there was no quote in the week before it."""
    end = int(moment.timestamp())
    window = (end - int(LOOK_BACK.total_seconds()), end)
    if venue == "kalshi":
        page = fetch_json(f"{API}/markets/candlesticks?market_tickers={market_id}&start_ts={window[0]}&end_ts={end}"
                          "&period_interval=60")["markets"]
        candles = page[0]["candlesticks"] if page else []
        if not candles:  # months after a show the market moves to the archive
            url = f"{API}/historical/markets/{market_id}/candlesticks?start_ts={window[0]}&end_ts={end}"
            try:
                candles = fetch_json(f"{url}&period_interval=60").get("candlesticks", [])
            except FetchError as error:
                if not str(error).startswith("404"):
                    raise
        return last_mid(candles, end)
    if venue == "polymarket":
        tokens = fetch_json(f"{CLOB}/markets/{market_id}")["tokens"]
        yes = next(t["token_id"] for t in tokens if t["outcome"].lower() == "yes")
        age = datetime.now(UTC) - moment  # the finest history that still reaches back far enough
        interval = "1w" if age < timedelta(days=6) else "1m" if age < timedelta(days=28) else "max"
        # Each point covers the hours after its time stamp, so only points that ended by then are safe to use.
        points = fetch_json(f"{HISTORY}?token_id={yes}&interval={interval}").get("data", [])
        past = [p for p in points if window[0] <= p["timestamp"] and p["timestamp"] + p["resolution_seconds"] <= end]
        return float(max(past, key=lambda p: p["timestamp"])["price"]) if past else None
    return None


def compare(ledger: pd.DataFrame, now: datetime | None = None, price=fetch_mid) -> pd.DataFrame:
    """Return each bet with its price when placed, the final price and the move in cents.

    A show that has not started yet is left "not yet": a price from today is not the final one.
    """
    now, rows = now or datetime.now(UTC), []
    for bet in ledger.to_dict("records"):
        moment = closing_time(bet["contest"])
        row = {"contest": bet["contest"], "candidate": bet["candidate"], "venue": bet["venue"],
               "then": bet["probability"], "paid": bet["cost"], "final": float("nan"), "won": bet["won"]}
        if moment is None:
            row["note"] = "show date unknown"
        elif now < moment:
            row["note"] = f"not yet, final price is at {moment:%Y-%m-%d %H:%M} UTC"
        else:
            found = price(bet["venue"], bet["market_id"], moment)
            row["note"] = "" if found is not None else "no quote found"
            row["final"] = float("nan") if found is None else found
        rows.append(row)
    table = pd.DataFrame(rows, columns=["contest", "candidate", "venue", "then", "paid", "final", "won", "note"])
    table["moved_cents"] = 100 * (table["final"] - table["then"])
    table["beyond_cost_cents"] = 100 * (table["final"] - table["paid"])
    return table


def summarize(table: pd.DataFrame) -> str:
    """Return one plain paragraph, by show, because bets on one show move together."""
    known = table[table["final"].notna()]
    if known.empty:
        return "No final prices yet."
    show = known["contest"].str.split("/").str[0]
    shows = "; ".join(f"{name} {part.mean():+.1f}c on {len(part)}" for name, part in known["moved_cents"].groupby(show))
    moved, paid = known["moved_cents"], known["beyond_cost_cents"]
    return (f"{(moved > 0).sum()} of {len(known)} bets moved our way, {moved.mean():+.1f}c on average ({shows}). "
            f"Against what we paid with the fee: {paid.mean():+.1f}c. {show.nunique()} show(s) is a lead at most, "
            "not proof.")
