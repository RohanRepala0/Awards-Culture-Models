"""Do favorites pay on Kalshi's daily and weekly markets, where there are enough bets to tell?

Design fixed on 25 December 2026, before reading any price for it:

- Why: favorites won too often on some award nights and not on others, and awards can never supply the thousand or so
  bets needed to settle it. A public working paper (Burgi, Deng and Whelan) also reports small gains on high prices.
- Markets: every settled event still in Kalshi's live archive from daily or weekly series with over a million contracts
  traded, leaving out sports and crypto.
- When: 24 hours before close for daily series, 72 hours for weekly ones. Events not yet open then are left out.
- Only events that close on the hour, the half hour or a minute to the hour, and only series where at least 80% do.
  Markets that close whenever the answer arrives would leak it through the decision time. (First written as the series'
  usual hour; that dropped nearly all weather, whose closing time moved in December. Changed before any result.)
- Bet: the favorites rule used for awards. Either side of a market qualifies if its mid is at least 75c, its spread at
  most 10c and its cost with the taker fee at most 97c. One bet per event: the qualifying side whose mid is nearest 86c.
- Main test: buy at the ask, pay the fee, hold to settlement; mean profit per contract, every event equal. Intervals
  resample whole dates, because one weather system or market move decides many events together.
- The earliest two thirds of the dates are read first. The rest are opened with `--holdout` after that is recorded.
- Pass: positive in both sets, and a 95% interval over all dates that is above zero. The split by category is only a
  lead for a new test, never a reason to trade.

Early dates, recorded before the later ones were opened: 767 bets on 24 dates with prices, won 668 against 689.7 needed;
-2.83c a contract [-4.84, -0.66], and -0.54c before costs [-2.56, 1.65]. The archive had no prices for older events.
"""

import argparse
import time

import numpy as np
import pandas as pd

from podium.audit import guard
from podium.fees import KALSHI_RATE, all_in
from podium.http import FetchError, fetch_json
from podium.sources.kalshi import API

AHEAD = {"daily": 24, "weekly": 72}
MIN_VOLUME = 1e6


def patiently(url: str) -> dict:
    for _ in range(20):
        try:
            return fetch_json(url, cache=True)
        except FetchError:
            time.sleep(3)
    raise FetchError(f"gave up on {url[:80]}")


def list_markets() -> pd.DataFrame:
    rows = []
    for series in patiently(f"{API}/series?include_volume=true")["series"]:
        if (series.get("frequency") not in AHEAD or series["category"] in ("Sports", "Crypto")
                or float(series.get("volume_fp") or 0) <= MIN_VOLUME):
            continue
        cursor = ""
        for _ in range(6):
            page = patiently(f"{API}/markets?series_ticker={series['ticker']}&status=settled&limit=1000{cursor}")
            rows += [{"category": series["category"], "frequency": series["frequency"], "series": series["ticker"],
                      "event": m["event_ticker"], "ticker": m["ticker"], "opened": m["open_time"],
                      "closed": m["close_time"], "yes_won": m["result"] == "yes"}
                     for m in page["markets"] if m["result"] in ("yes", "no")]
            if not page.get("cursor"):
                break
            cursor = f"&cursor={page['cursor']}"
    table = pd.DataFrame(rows).drop_duplicates("ticker")
    for column in ("opened", "closed"):
        table[column] = pd.to_datetime(table[column], utc=True, format="ISO8601")
    # An event's scheduled close is its latest one; a market can close early once its answer is known.
    close = table.groupby("event")["closed"].transform("max")
    on_time = close.dt.minute.isin([0, 30, 59]) & (close.dt.second == 0)
    events = pd.DataFrame({"event": table["event"], "series": table["series"], "on_time": on_time})
    events = events.drop_duplicates("event")
    regular = events.groupby("series")["on_time"].mean() >= 0.8
    kept = events["event"][events["on_time"] & events["series"].map(regular)]
    print(f"series dropped for irregular closes: {', '.join(regular.index[~regular]) or 'none'}")
    table["moment"] = (close - pd.to_timedelta(table["frequency"].map(AHEAD), unit="h")).dt.floor("h")
    table = table[table["event"].isin(kept)]
    table = table[(table["opened"] < table["moment"]) & (table["closed"] > table["moment"])]
    table["date"] = table["moment"].dt.date
    return table.reset_index(drop=True)


def add_quotes(table: pd.DataFrame) -> pd.DataFrame:
    """Add each market's last hourly bid and ask at its decision time."""
    quotes = {}
    for moment, group in table.groupby("moment"):
        end, tickers = int(moment.timestamp()), sorted(group["ticker"])
        for i in range(0, len(tickers), 100):
            page = patiently(f"{API}/markets/candlesticks?market_tickers={','.join(tickers[i:i + 100])}"
                             f"&start_ts={end - 6 * 3600}&end_ts={end}&period_interval=60")
            for item in page["markets"]:
                past = [c for c in item["candlesticks"] if c["end_period_ts"] <= end]
                if past:
                    quotes[item["market_ticker"]] = tuple(
                        float(past[-1][side]["close_dollars"]) for side in ("yes_bid", "yes_ask"))
    table = table[table["ticker"].isin(quotes)].copy()
    table[["bid", "ask"]] = [quotes[t] for t in table["ticker"]]
    return table


def choose(table: pd.DataFrame) -> pd.DataFrame:
    """Return one favorite per event, on whichever side qualifies."""
    yes = table.assign(side="yes", cost_at=table["ask"], won=table["yes_won"].astype(float))
    no = table.assign(side="no", cost_at=1 - table["bid"], won=1 - table["yes_won"].astype(float))
    mid = (table["bid"] + table["ask"]) / 2
    both = pd.concat([yes.assign(mid=mid), no.assign(mid=1 - mid)], ignore_index=True)
    both = both[(both["mid"] >= 0.75) & (both["ask"] - both["bid"] <= 0.10 + 1e-9) & (both["cost_at"] < 1)].copy()
    both["cost"] = [all_in(price, KALSHI_RATE) for price in both["cost_at"]]
    both = both[both["cost"] <= 0.97 + 1e-9]
    both["far"] = (both["mid"] - 0.86).abs().round(6)
    picked = both.sort_values(["event", "far", "ticker", "side"]).drop_duplicates("event").copy()
    picked["profit"] = picked["won"] - picked["cost"]
    picked["gross"] = picked["won"] - picked["mid"]
    return picked


def line(label: str, part: pd.DataFrame, column: str = "profit") -> str:
    days = part.groupby("date")[column].agg(["sum", "size"]).to_numpy()
    draws = days[np.random.default_rng(0).integers(0, len(days), (10000, len(days)))].sum(axis=1)
    low, high = np.quantile(100 * draws[:, 0] / draws[:, 1], [0.025, 0.975])
    return (f"{label:<34} {len(part):>5} bets {len(days):>3} dates  won {part['won'].sum():.0f}, needed "
            f"{part['cost'].sum():.1f}  {100 * part[column].mean():+.2f}c [{low:+.2f}, {high:+.2f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true", help="also open the latest third of the dates")
    holdout = parser.parse_args().holdout
    markets = list_markets()
    dates = sorted(markets["date"].unique())
    cut = dates[len(dates) * 2 // 3]
    print(f"{len(markets)} markets, {markets['event'].nunique()} events, {len(dates)} dates; holdout from {cut}")
    if not holdout:
        markets = markets[markets["date"] < cut]
    quoted = add_quotes(markets)
    guard(quoted, ["ticker"], [("bid", "ask")], "yes_won")
    bets = choose(quoted)
    print(f"{quoted['event'].nunique()} events with quotes, {len(bets)} with a favorite")
    groups = {"early": bets[bets["date"] < cut], "late": bets[bets["date"] >= cut], "all": bets}
    for name, part in groups.items():
        if len(part) and (holdout or name == "early"):
            print(line(f"MAIN {name}", part))
            print(line(f"  before costs, {name}", part, "gross"))
    for column in ("category", "frequency", "side"):
        for name, part in bets.groupby(column):
            print(line(f"  {name}", part))
    for name, part in bets.groupby(pd.cut(bets["mid"], [0.7499, 0.8, 0.85, 0.9, 0.97])):
        print(line(f"  mid {name}", part))
