"""Would small two-sided quotes on Rotten Tomatoes markets have lost less than Kalshi's rewards now pay?

Loss side, design fixed on 25 December 2026 before reading any result:

- Films: every settled KXRT film still in Kalshi's live archive. Final seven days before settlement.
- Each hour, if the mid is 10c-90c and the spread at most 10c, rest 100 contracts at the best bid and 100 at the best
  ask, as they stood when the hour began. Never hold more than 300 contracts either way. No maker fee. Hold to the end.
- An order fills once per hour. Back of the queue: only when a trade prints through its price. Front of the queue: when
  one prints at it. Candles do not show the queue, but a small newcomer behind thousands of contracts is near the back.
  (These were first called the kind and front cases; the results showed that was the wrong way round.)
- Main number: dollars per market per day quoted, films weighted equally, intervals by resampling films.
- Side check: leave out the last 24 hours.
- Added after the hourly result, to be fair to a faster trader: `--minutes` refreshes the quotes, and allows a fill,
  every minute instead of every hour. Nothing else changes.

The reward side comes from live books (`--live`): the share 100 contracts a side would earn at that moment.
"""

import argparse
import time

import numpy as np
import pandas as pd

from podium.http import FetchError, fetch_json
from podium.rewards import parse_side, reward_share
from podium.sources.kalshi import API

SIZE, LIMIT, HOURS = 100, 300, 168


def patiently(url: str, cache: bool = False) -> dict:
    for _ in range(12):
        try:
            return fetch_json(url, cache=cache)
        except FetchError:
            time.sleep(3)
    raise FetchError(f"gave up on {url[:80]}")


def quote_market(candles: list[dict], close: int, won: bool, front: bool, stop: int) -> dict:
    """Walk one market hour by hour and return its profit in dollars, hours quoted and contracts filled."""
    held = cash = filled = hours = 0
    for before, now in zip(candles, candles[1:], strict=False):
        bid, ask = (float(before[side]["close_dollars"]) for side in ("yes_bid", "yes_ask"))
        left = (close - before["end_period_ts"]) / 3600
        if not stop < left <= HOURS or not 0.10 <= (bid + ask) / 2 <= 0.90 or ask - bid > 0.10 + 1e-9:
            continue
        hours += (now["end_period_ts"] - before["end_period_ts"]) / 3600
        price = now["price"]
        if price.get("low_dollars") is None:
            continue
        low, high = float(price["low_dollars"]), float(price["high_dollars"])
        slack = 1e-9 if front else -1e-9
        buy = held < LIMIT and low < bid + slack
        sell = held > -LIMIT and high > ask - slack
        held += SIZE * (buy - sell)
        cash += SIZE * (sell * ask - buy * bid)
        filled += SIZE * (buy + sell)
    return {"profit": cash + held * won, "hours": hours, "filled": filled}


def by_minute(ticker: str, hourly: list[dict]) -> list[dict]:
    """Return one market's minute candles for the stretches in which its hourly candles say it would be quoted."""
    wanted = [c["end_period_ts"] for c in hourly
              if 0.05 < (float(c["yes_bid"]["close_dollars"]) + float(c["yes_ask"]["close_dollars"])) / 2 < 0.95]
    out: dict[int, dict] = {}
    if wanted:
        for start in range(min(wanted) - 3600, max(wanted) + 3600, 4900 * 60):
            end = min(start + 4900 * 60, max(wanted) + 3600)
            page = patiently(f"{API}/markets/candlesticks?market_tickers={ticker}&start_ts={start}&end_ts={end}"
                             "&period_interval=1", cache=True)["markets"]
            out |= {c["end_period_ts"]: c for m in page for c in m["candlesticks"]}
    return [out[t] for t in sorted(out)]


def past(minutes: bool) -> None:
    settled = patiently(f"{API}/markets?series_ticker=KXRT&status=settled&limit=1000", cache=True)["markets"]
    films: dict[str, dict] = {}
    for market in settled:
        if market["result"] in ("yes", "no"):
            films.setdefault(market["event_ticker"], {})[market["ticker"]] = market
    rows = []
    for film, markets in films.items():
        close = int(max(pd.Timestamp(m["close_time"]) for m in markets.values()).timestamp())
        tickers = sorted(markets)
        for i in range(0, len(tickers), 20):
            page = patiently(
                f"{API}/markets/candlesticks?market_tickers={','.join(tickers[i:i + 20])}"
                f"&start_ts={close - (HOURS + 1) * 3600}&end_ts={close}&period_interval=60", cache=True)
            for item in page["markets"]:
                won = markets[item["market_ticker"]]["result"] == "yes"
                candles = by_minute(item["market_ticker"], item["candlesticks"]) if minutes else item["candlesticks"]
                for front in (False, True):
                    for stop in (0, 24):
                        out = quote_market(candles, close, won, front, stop)
                        rows.append({"film": film, "case": "front" if front else "back", "stop": stop} | out)
    table = pd.DataFrame(rows)
    rng = np.random.default_rng(0)
    for (stop, case), part in table.groupby(["stop", "case"]):
        film = part.groupby("film")[["profit", "hours", "filled"]].sum()
        film = film[film["hours"] > 0]
        daily = (film["profit"] / film["hours"] * 24).to_numpy()
        means = daily[rng.integers(0, len(daily), (10000, len(daily)))].mean(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
        print(f"stop {stop:>2}h before, {case:<5}: {len(film)} films, {film['hours'].sum() / 24:.0f} market-days, "
              f"${daily.mean():+.2f} a market-day [{low:+.2f}, {high:+.2f}], "
              f"{film['filled'].sum() / film['hours'].sum() * 24:.0f} contracts filled a market-day, "
              f"{100 * film['profit'].sum() / film['filled'].sum():+.2f}c a contract, "
              f"{(film['profit'] > 0).sum()} films up")
    print(table[(table["stop"] == 0)].groupby(["film", "case"])["profit"].sum().unstack().round(0).to_string())


def live() -> pd.DataFrame:
    """Return one row per rewarded market now: the daily reward and the share a small quote would earn."""
    programs, cursor = [], ""
    while True:
        page = patiently(f"{API}/incentive_programs?status=active&series_ticker=KXRT&limit=1000{cursor}")
        programs += page["incentive_programs"]
        if not page.get("next_cursor"):
            break
        cursor = f"&cursor={page['next_cursor']}"
    daily: dict[str, float] = {}
    for p in programs:
        days = (pd.Timestamp(p["end_date"]) - pd.Timestamp(p["start_date"])).total_seconds() / 86400
        daily[p["market_ticker"]] = daily.get(p["market_ticker"], 0) + p["period_reward"] / 1e4 / days
    tickers, rows, now = sorted(daily), [], pd.Timestamp.now("UTC").floor("s")
    for i in range(0, len(tickers), 100):
        query = "&".join(f"tickers={t}" for t in tickers[i:i + 100])
        for item in patiently(f"{API}/markets/orderbooks?{query}")["orderbooks"]:
            yes, no = (parse_side(item["orderbook_fp"].get(f"{side}_dollars")) for side in ("yes", "no"))
            bid, ask = max(yes, default=0), 100 - max(no, default=0)
            rows.append({"time": now, "market": item["ticker"], "bid": bid, "ask": ask, "reward": daily[item["ticker"]],
                         "share": reward_share(yes, no, SIZE), "share_large": reward_share(yes, no, 5 * SIZE)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", metavar="CSV", help="append one snapshot of live reward shares to this file")
    parser.add_argument("--minutes", action="store_true", help="refresh the past quotes every minute, not every hour")
    options = parser.parse_args()
    if options.live:
        with open(options.live, "a") as file:
            live().to_csv(file, index=False, header=file.tell() == 0)
    else:
        past(options.minutes)
