"""Selling overpriced YES on the first day of a weekly culture market, replayed from Kalshi's public prices and trades.

The rule is the one published at github.com/taytay135792/kalshi-netflix-data, rebuilt here without its code. It is
frozen: `netflix_forward.py` scores new weeks with it, so changing a constant below would spoil that test.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .fees import KALSHI_RATE, taker_fee
from .http import FetchError, fetch_json
from .sources.kalshi import API

STEP, HOURS, CLIP, CAP, MAKER_RATE = 600, 24, 5, 25, 0.0175


def patiently(url: str, cache: bool = False) -> dict:
    for _ in range(20):
        try:
            return fetch_json(url, cache=cache)
        except FetchError:
            time.sleep(3)
    raise FetchError(f"gave up on {url[:80]}")


def finished(table: pd.DataFrame) -> set[str]:
    """Return the events that settled properly: every market yes or no, and one winner at most.

    An event with no winner counts. It means the title that won was not listed, so every listed title lost, which nobody
    knew when they traded. Until 29 December 2026 these events were dropped, which made selling look worse than it was.
    """
    clear = table["result"].isin(["yes", "no"]).groupby(table["event"]).all()
    winners = table["result"].eq("yes").groupby(table["event"]).sum()
    return set(clear.index[clear & (winners <= 1)])


def list_markets(series_areas: dict[str, str], cache: bool = True) -> pd.DataFrame:
    """Return the settled markets listed within an hour of their event's first one. `cache` suits finished studies."""
    rows = []
    for series, area in series_areas.items():
        # Live scoring asks for every status, so that an event still waiting for one title is seen as unfinished.
        for path in ("historical/markets?", "markets?status=settled&" if cache else "markets?"):
            cursor = ""
            while True:
                page = patiently(f"{API}/{path}series_ticker={series}&limit=1000{cursor}", cache=cache)
                rows += [{"area": area, "event": m["event_ticker"], "ticker": m["ticker"], "title": m["yes_sub_title"],
                          "opened": m["open_time"], "closed": m["close_time"], "result": m["result"],
                          "archived": path.startswith("hist")} for m in page["markets"]]
                if not page.get("cursor"):
                    break
                cursor = f"&cursor={page['cursor']}"
    table = pd.DataFrame(rows).drop_duplicates("ticker")
    for column in ("opened", "closed"):
        table[column] = pd.to_datetime(table[column], utc=True, format="ISO8601")
    table["start"] = table.groupby("event")["opened"].transform("min")
    close = table.groupby("event")["closed"].transform("max")
    table["week"] = close.dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
    settled = table["event"].isin(finished(table))
    listed = table["opened"] <= table["start"] + pd.Timedelta(hours=1)
    return table[settled & listed & table["result"].isin(["yes", "no"])].reset_index(drop=True)


def collect(m) -> dict:
    """Return a market's quotes at every 10-minute mark of the first day, and the trades where someone bought YES."""
    start = int(m.start.timestamp())
    window = f"start_ts={start}&end_ts={start + HOURS * 3600}&period_interval=1"
    if m.archived:
        candles, suffix = patiently(f"{API}/historical/markets/{m.ticker}/candlesticks?{window}")["candlesticks"], ""
    else:
        page = patiently(f"{API}/markets/candlesticks?market_tickers={m.ticker}&{window}")["markets"]
        candles, suffix = (page[0]["candlesticks"] if page else []), "_dollars"
    marks, i, last = [], 0, None
    for k in range(1, HOURS * 3600 // STEP):
        while i < len(candles) and candles[i]["end_period_ts"] <= start + k * STEP:
            bid, ask = (candles[i][side][f"close{suffix}"] for side in ("yes_bid", "yes_ask"))
            last, i = (float(bid), float(ask)) if bid is not None and ask is not None else last, i + 1
        if last:
            marks.append([k, *last])
    trades, cursor = [], ""
    path = "historical/trades" if m.archived else "markets/trades"
    while any(float(c.get("volume" if m.archived else "volume_fp") or 0) for c in candles):
        page = patiently(f"{API}/{path}?ticker={m.ticker}&limit=1000&min_ts={start}"
                         f"&max_ts={start + HOURS * 3600}{cursor}")
        trades += [[pd.Timestamp(t["created_time"]).timestamp() - start, float(t["yes_price_dollars"]),
                    float(t["count_fp"])] for t in page["trades"]
                   if t["taker_outcome_side"] == "yes" and not t["is_block_trade"]]
        if not page.get("cursor"):
            break
        cursor = f"&cursor={page['cursor']}"
    return {"ticker": m.ticker, "marks": marks, "trades": sorted(trades)}


def offer_price(bid: float, ask: float) -> float:
    """Return the rule's asking price for YES: 0.65 x mid + 10c, rounded up, at least 1c above the bid."""
    price = math.ceil(round(((bid + ask) / 2 * 0.65 + 0.10) * 100, 6)) / 100
    return min(max(price, round(bid + 0.01, 2)), 0.99)


def rest(marks: list, trades: list, won: bool) -> tuple[float, float]:
    """Return (profit, contracts) of the resting offers."""
    offers, profit, held = {k: offer_price(bid, ask) for k, bid, ask in marks}, 0.0, 0.0
    for seconds, price, count in trades:
        offer = offers.get(int(seconds // STEP))
        if offer is None or price <= offer + 1e-9 or held >= CAP:
            continue
        size = min(count, CLIP, CAP - held)
        held += size
        profit += size * (offer - won - taker_fee(offer, MAKER_RATE))
    return profit, held


def sell_now(marks: list, won: bool) -> float | None:
    """Return the profit of selling one contract at the first bid that reaches the rule's price."""
    for _, bid, ask in marks:
        target = math.ceil(round(((bid + ask) / 2 * 0.65 + 0.10) * 100, 6)) / 100
        if ask - bid <= 0.10 + 1e-9 and bid >= target - 1e-9:
            return bid - won - taker_fee(bid, KALSHI_RATE)
    return None


def interval(part: pd.DataFrame, confidence: float) -> tuple[float, float]:
    """Return the range of profit in cents per contract, resampling whole weeks."""
    weeks = part.groupby("week")[["profit", "size"]].sum().to_numpy(float)
    draws = weeks[np.random.default_rng(0).integers(0, len(weeks), (20000, len(weeks)))].sum(axis=1)
    return tuple(100 * np.quantile(draws[:, 0] / draws[:, 1], [(1 - confidence) / 2, (1 + confidence) / 2]))


def line(label: str, part: pd.DataFrame, confidence: float) -> str:
    part = part[part["size"] > 0]
    if part["week"].nunique() < 5:
        return f"{label:<22} too few weeks"
    low, high = interval(part, confidence)
    weeks = part.groupby("week")["profit"].sum()
    return (f"{label:<22} {part['size'].sum():>6.0f} contracts {part['ticker'].nunique():>4} titles "
            f"{len(weeks):>3} weeks  "
            f"{100 * part['profit'].sum() / part['size'].sum():+6.1f}c [{low:+.1f}, {high:+.1f}]  "
            f"${part['profit'].sum():+.0f}, {100 * (weeks > 0).mean():.0f}% of weeks up")


def halves(label: str, part: pd.DataFrame) -> None:
    part = part[part["size"] > 0]
    weeks = sorted(part["week"].unique())
    old, new = part[part["week"] < weeks[len(weeks) // 2]], part[part["week"] >= weeks[len(weeks) // 2]]
    rng, sums = np.random.default_rng(1), []
    for half in (old, new):
        table = half.groupby("week")[["profit", "size"]].sum().to_numpy(float)
        draw = table[rng.integers(0, len(table), (20000, len(table)))].sum(axis=1)
        sums.append(100 * draw[:, 0] / draw[:, 1])
    low, high = np.quantile(sums[1] - sums[0], [0.025, 0.975])
    print(line(f"{label} first half", old, 0.95))
    print(line(f"{label} second half", new, 0.95))
    print(f"{'  change':<22} 95% range [{low:+.1f}, {high:+.1f}]c")


def collect_all(markets: pd.DataFrame, work: Path) -> tuple[dict[str, dict], int]:
    """Return every market's prices, downloading the missing ones into `work`, and how many were downloaded."""
    have = {json.loads(row)["ticker"]: json.loads(row) for row in work.open()} if work.exists() else {}
    waiting = [m for m in markets.itertuples() if m.ticker not in have]
    if waiting:
        print(f"{len(waiting)} of {len(markets)} markets to download", flush=True)
        with ThreadPoolExecutor(3) as pool, work.open("a") as file:
            for item in pool.map(collect, waiting):
                have[item["ticker"]] = item
                file.write(json.dumps(item) + "\n")
                file.flush()
    return have, len(waiting)


def score(markets: pd.DataFrame, have: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the profit of the resting offers and of selling at once, one row per market."""
    rows, sales = [], []
    for m in markets.itertuples():
        item, base = have[m.ticker], {"area": m.area, "week": m.week, "event": m.event, "ticker": m.ticker}
        profit, size = rest(item["marks"], item["trades"], m.result == "yes")
        rows.append(base | {"profit": profit, "size": size, "buys": len(item["trades"])})
        sale = sell_now(item["marks"], m.result == "yes")
        if sale is not None:
            sales.append(base | {"profit": sale, "size": 1.0})
    return pd.DataFrame(rows), pd.DataFrame(sales, columns=["area", "week", "event", "ticker", "profit", "size"])


def report(markets: pd.DataFrame, have: dict[str, dict], areas: tuple[str, ...], confidence: float, holdout: bool,
           cut: pd.Timestamp) -> None:
    """Print both ways of selling, by area, for the weeks given."""
    for name, table in zip(("offers", "sell now"), score(markets, have), strict=True):
        print()
        for area in areas:
            part = table[table["area"] == area]
            print(line(f"{name} {area} older", part[part["week"] < cut], confidence))
            if holdout:
                print(line(f"{name} {area} sealed", part[part["week"] >= cut], confidence))
