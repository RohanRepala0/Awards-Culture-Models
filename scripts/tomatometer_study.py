"""Do Kalshi's Rotten Tomatoes markets expect scores that are too high, because fans are too hopeful?

Design fixed on 25 December 2026, before reading any price for it:

- Films: every settled KXRT film. The earliest two thirds are read first; the rest stay unread until that result is
  known, and are opened with `--holdout`.
- Five days (120 hours) before settlement, take the score level whose YES mid is nearest 50c, if that mid is between
  20c and 80c and the spread is at most 10c. One level per film, so every film counts once.
- Main test: buy NO at the ask, pay the taker fee, hold to settlement.
- Worth pursuing only if the mean profit is positive in both sets and its 95% interval over all films is above zero.
- Side checks, never grounds for trading: buying YES instead; the gap before costs; and the final score minus the score
  the prices implied, which is a more sensitive measure of over-hope.

Early set, recorded before the later films were opened: 63 of 68 films had a usable level; buying NO made -7.1c
[-19.0, 4.4] and buying YES -0.5c [-12.1, 11.3]; final scores beat implied scores by 0.8 points [-1.2, 2.9].
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from podium.audit import guard
from podium.fees import KALSHI_RATE, all_in
from podium.http import fetch_json
from podium.sources.kalshi import API

AHEAD = 120 * 3600


def list_films() -> list[tuple[str, list[dict], bool]]:
    """Return (event, markets by score level, archived) for every settled film, oldest first."""
    found: dict[str, dict] = {}
    for path in ("historical/markets?", "markets?status=settled&"):
        cursor = ""
        while True:
            page = fetch_json(f"{API}/{path}series_ticker=KXRT&limit=1000{cursor}", cache=True)
            for market in page["markets"]:
                if market["result"] in ("yes", "no"):
                    new = {"markets": {}, "archived": path.startswith("hist")}
                    film = found.setdefault(market["event_ticker"], new)
                    film["markets"].setdefault(market["ticker"], market)
            if not page.get("cursor"):
                break
            cursor = f"&cursor={page['cursor']}"
    films = [(event, sorted(film["markets"].values(), key=lambda m: float(m["floor_strike"])), film["archived"])
             for event, film in found.items()]
    return sorted(films, key=lambda film: (max(m["close_time"] for m in film[1]), film[0]))


def quote_reader(markets: list[dict], archived: bool, moment: int):
    """Return a function giving a level's (bid, ask) at a moment, reading as little as possible."""
    window = f"start_ts={moment - 3 * 86400}&end_ts={moment}&period_interval=60"

    def last(candles: list[dict], suffix: str) -> tuple[float, float] | None:
        past = [c for c in candles if c["end_period_ts"] <= moment]
        return tuple(float(past[-1][side][f"close{suffix}"]) for side in ("yes_bid", "yes_ask")) if past else None

    if not archived:
        tickers = ",".join(m["ticker"] for m in markets)
        page = fetch_json(f"{API}/markets/candlesticks?market_tickers={tickers}&{window}", cache=True)["markets"]
        quotes = {m["market_ticker"]: last(m["candlesticks"], "_dollars") for m in page}
        return lambda i: quotes.get(markets[i]["ticker"])

    seen: dict[int, tuple[float, float] | None] = {}

    def read(i: int) -> tuple[float, float] | None:
        if i not in seen:
            url = f"{API}/historical/markets/{markets[i]['ticker']}/candlesticks?{window}"
            seen[i] = last(fetch_json(url, cache=True)["candlesticks"], "")
        return seen[i]

    return read


def study(film: tuple[str, list[dict], bool]) -> dict:
    event, markets, archived = film
    close = max(pd.Timestamp(m["close_time"]) for m in markets)
    row = {"event": event, "date": str(close.date())}
    moment = int(close.timestamp()) - AHEAD
    markets = [m for m in markets if pd.Timestamp(m["open_time"]).timestamp() <= moment]
    if len(markets) < 2:
        return row | {"skip": "not open five days before"}
    read = quote_reader(markets, archived, moment)
    usable = {}

    def mid(i: int) -> float | None:
        quote = read(i)
        if quote is None or quote[1] - quote[0] > 0.10 + 1e-9:
            return None
        usable[i] = quote
        return sum(quote) / 2

    # Prices fall as the level rises, so halving finds the crossing of 50c. A level nobody quotes breaks the search,
    # and then every level is read.
    low, high = -1, len(markets)
    while high - low > 1:
        middle = (low + high) // 2
        value = mid(middle)
        if value is None:
            for i in range(len(markets)):
                mid(i)
            break
        low, high = (middle, high) if value > 0.5 else (low, middle)
    if not usable:
        return row | {"skip": "no usable quote"}
    mids = {i: sum(q) / 2 for i, q in usable.items()}
    best = min(mids, key=lambda i: (abs(mids[i] - 0.5), i))
    if not 0.20 <= mids[best] <= 0.80:
        return row | {"skip": "no level between 20c and 80c"}
    bid, ask = usable[best]
    won = float(markets[best]["result"] == "yes")
    levels = {i: float(m["floor_strike"]) for i, m in enumerate(markets)}
    above, below = [i for i in mids if mids[i] > 0.5], [i for i in mids if mids[i] <= 0.5]
    implied = np.nan
    if above and below:
        i, j = max(above), min(below)
        implied = levels[i] + (mids[i] - 0.5) / (mids[i] - mids[j]) * (levels[j] - levels[i])
    yes = [levels[i] for i, m in enumerate(markets) if m["result"] == "yes"]
    no = [levels[i] for i, m in enumerate(markets) if m["result"] == "no"]
    final = (max(yes) + min(no)) / 2 if yes and no else np.nan
    return row | {
        "level": levels[best], "bid": bid, "ask": ask, "mid": mids[best], "spread": ask - bid,
        "won": won, "implied": implied, "final": final,
        "buy_no": 1 - won - all_in(1 - bid, KALSHI_RATE), "buy_yes": won - all_in(ask, KALSHI_RATE),
        "gap": won - mids[best], "score_error": final - implied,
    }


def line(label: str, values: pd.Series, scale: float = 100) -> str:
    values = values.dropna().to_numpy() * scale
    means = values[np.random.default_rng(0).integers(0, len(values), (10000, len(values)))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return f"{label:<44} n={len(values):<3} {values.mean():+6.2f} [{low:+.1f}, {high:+.1f}]"


def show(label: str, table: pd.DataFrame) -> None:
    print(f"\n{label}: {len(table)} films, median spread {100 * table['spread'].median():.0f}c. Cents per contract")
    print(line("MAIN: buy NO, after costs", table["buy_no"]))
    print(line("buy YES, after costs", table["buy_yes"]))
    print(line("YES result minus mid price", table["gap"]))
    print(line("final score minus implied score, points", table["score_error"], 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true", help="also open the latest third")
    films = list_films()
    split = len(films) * 2 // 3
    chosen = films if parser.parse_args().holdout else films[:split]
    with ThreadPoolExecutor(2) as pool:
        table = pd.DataFrame(list(pool.map(study, chosen)))
    table["set"] = ["early" if i < split else "late" for i in range(len(table))]
    if "skip" in table:
        print(table[table["skip"].notna()].groupby(["set", "skip"]).size().to_string())
        table = table[table["skip"].isna()]
    guard(table, ["event"], [("bid", "ask")], "won")
    shown = ["event", "date", "level", "mid", "spread", "won", "implied", "final", "buy_no"]
    print(table[shown].round(3).to_string(index=False))
    for name, part in table.groupby("set"):
        show(name, part)
    if table["set"].nunique() > 1:
        show("all", table)
