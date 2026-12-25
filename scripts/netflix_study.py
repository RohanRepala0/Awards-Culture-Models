"""Are titles on Kalshi's "#2 on Netflix" markets overpriced on the day the market opens, and has the gap closed?

The idea and the selling rule come from github.com/taytay135792/kalshi-netflix-data, which reports about +15c a contract
on December 2025 to December 2026. Its author chose the rule on most of those same weeks. This is an independent rebuild
with this project's checks; no code is copied. Design fixed on 25 December 2026, before downloading any price for it:

- Markets: the weekly #2 US show and movie ("us"), which the author used, and the weekly #2 worldwide show and movie
  ("global"), which the author did not. Global is the fresh test of the same idea.
- Titles: those listed within an hour of the event's first market. Only the event's first 24 hours.
- MAIN, resting offers, the author's rule: every 10 minutes offer to sell YES at 0.65 x mid + 10c, rounded up, and at
  least 1c above the bid. An offer fills only when a real buyer pays more than it: at most 5 contracts per trade and 25
  per title. Maker fee charged at 0.0175 x p x (1 - p), though these series list none. Hold to settlement.
- Taker check: could someone just sell at once? The first time, at a 10-minute mark, the bid is at or above that same
  offer price with a spread of at most 10c, sell one contract at the bid and pay the taker fee. One sale per title.
- Profit is per contract. Intervals resample whole chart weeks, because the markets in one week share titles.
- The bar is a 98.75% interval, not 95%: this is the fourth idea tried on culture markets.
- Sealed: the newest third of the weeks, opened with `--holdout` after the older result is recorded. The author has seen
  the US ones, so only the global ones are fresh.
- Pass: MAIN makes money on older US, sealed US and global separately, and the range over everything is above zero.
- What it can show: about 56 weeks reveal roughly 15c a contract or more, just enough to confirm the claim, not less.

Has it been patched? If traders closed a real gap, profit was there early and shrank. Fixed in advance: compare MAIN in
the first and second half of the weeks opened. Call it patched only if the first half is above zero and the drop's own
95% range excludes zero. `--patched` asks the same of culture favorites: price gap and spread by half-year, older dates
only, so nothing sealed is read.

Older weeks (before 17 August 2026), recorded before the rest were opened. Offers: US +8.0c a contract [-1.1, 16.4] on
36 weeks; global -16.0c [-32.3, 1.5] on 22 weeks; together +2.4c [-7.8, 11.9]. First half +1.5c, second half +3.2c,
change [-13.2, 18.3]. Selling at once: US +9.4c [-11.8, 29.9] on 39 sales, global -6.7c on 13.

Result: failed. Sealed US +8.5c [-4.6, 21.1], sealed global -26.3c [-52.3, 1.4], everything +1.5c [-6.5, 9.1].
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from podium.check import choose, load, read_idea, seal_date
from podium.fees import KALSHI_RATE, taker_fee
from podium.http import FetchError, fetch_json
from podium.sources.kalshi import API

SERIES = {"KXNETFLIXRANKSHOWRUNNERUP": "us", "KXNETFLIXRANKMOVIERUNNERUP": "us",
          "KXNETFLIXRANKSHOWGLOBAL2": "global", "KXNETFLIXRANKMOVIEGLOBAL2": "global"}
STEP, HOURS, CLIP, CAP, MAKER_RATE, BAR = 600, 24, 5, 25, 0.0175, 0.9875


def patiently(url: str, cache: bool = False) -> dict:
    for _ in range(20):
        try:
            return fetch_json(url, cache=cache)
        except FetchError:
            time.sleep(3)
    raise FetchError(f"gave up on {url[:80]}")


def list_markets() -> pd.DataFrame:
    rows = []
    for series, area in SERIES.items():
        for path in ("historical/markets?", "markets?status=settled&"):
            cursor = ""
            while True:
                page = patiently(f"{API}/{path}series_ticker={series}&limit=1000{cursor}", cache=True)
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
    # A void event settles nobody as the winner, so it says nothing about the price.
    settled = table["result"].eq("yes").groupby(table["event"]).transform("sum") == 1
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
    weeks = part.groupby("week")[["profit", "size"]].sum().to_numpy(float)
    draws = weeks[np.random.default_rng(0).integers(0, len(weeks), (20000, len(weeks)))].sum(axis=1)
    return tuple(100 * np.quantile(draws[:, 0] / draws[:, 1], [(1 - confidence) / 2, (1 + confidence) / 2]))


def line(label: str, part: pd.DataFrame, confidence: float = BAR) -> str:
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


def patched() -> None:
    table = load("culture")
    older = table[table["date"] < seal_date(table, "culture")]
    bets = choose(read_idea(Path(__file__).resolve().parents[1] / "ideas" / "culture-favorites.toml"), older)
    bets["period"] = bets["date"].dt.year.astype(str) + np.where(bets["date"].dt.month <= 6, " H1", " H2")
    print("culture favorites, 3 days out, older dates: before costs, then what costs took")
    for period, part in bets.groupby("period"):
        gap = part.assign(profit=part["won"] - part["price"], size=1.0, week=part["group"])
        low, high = interval(gap, 0.95) if part["group"].nunique() > 1 else (np.nan, np.nan)
        print(f"  {period}  {len(part):>4} bets  {100 * gap['profit'].mean():+5.1f}c [{low:+.1f}, {high:+.1f}]  "
              f"spread {100 * (part['ask'] - part['bid']).mean():.1f}c, "
              f"costs {100 * (part['cost'] - part['price']).mean():.1f}c")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", help="downloaded prices, one market per line; missing ones are fetched")
    parser.add_argument("--holdout", action="store_true", help="also open the newest third of the weeks")
    parser.add_argument("--patched", action="store_true", help="only the culture favorites check")
    options = parser.parse_args()
    if options.patched:
        patched()
        raise SystemExit
    markets, work = list_markets(), Path(options.work)
    have = {json.loads(row)["ticker"]: json.loads(row) for row in work.open()} if work.exists() else {}
    waiting = [m for m in markets.itertuples() if m.ticker not in have]
    if waiting:
        print(f"{len(waiting)} of {len(markets)} markets to download", flush=True)
        with ThreadPoolExecutor(3) as pool, work.open("a") as file:
            for item in pool.map(collect, waiting):
                file.write(json.dumps(item) + "\n")
                file.flush()
        print("downloaded; run again for the result")
        raise SystemExit
    weeks = sorted(markets["week"].unique())
    cut = weeks[len(weeks) * 2 // 3]
    if not options.holdout:
        markets = markets[markets["week"] < cut]
    print(f"{markets['event'].nunique()} events, {markets['week'].nunique()} weeks; sealed from {cut:%Y-%m-%d}")
    rows, sales = [], []
    for m in markets.itertuples():
        item, base = have[m.ticker], {"area": m.area, "week": m.week, "ticker": m.ticker}
        profit, size = rest(item["marks"], item["trades"], m.result == "yes")
        rows.append(base | {"profit": profit, "size": size})
        sale = sell_now(item["marks"], m.result == "yes")
        if sale is not None:
            sales.append(base | {"profit": sale, "size": 1.0})
    for name, table in (("offers", pd.DataFrame(rows)), ("sell now", pd.DataFrame(sales))):
        print()
        for area in ("us", "global"):
            part = table[table["area"] == area]
            print(line(f"{name} {area} older", part[part["week"] < cut]))
            if options.holdout:
                print(line(f"{name} {area} sealed", part[part["week"] >= cut]))
        print(line(f"{name} everything", table))
        halves(name, table)
