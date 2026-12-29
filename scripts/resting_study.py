"""Is it better to buy favorites with a resting order than at the ask, and are the fills the bad ones?

Design fixed on 25 December 2026, before reading any price for it:

- Contests: settled Kalshi award markets in series with no maker fee today: Oscars, Golden Globes, Critics Choice,
  BAFTA, Emmys, and the four general-field Grammys. The winner must settle within three days of the show.
- Favorite: as in `podium/favorites.py`, at 00:00 UTC six days before the show's date: mid above 75c, spread of at most
  10c, cost at the ask of at most 97c after the fee. One per contest.
- Resting order: bid 1c above the best bid, or join the best bid when the spread is 1c. Cancelled at 23:00 UTC on the
  show's date (15:00 for BAFTA, which is held in the UK afternoon; the first run missed that and was corrected). It
  counts as filled only if a later trade printed at its price or lower.
- Compared with paying the ask and the taker fee at the same moment. Both are held to settlement; no fill earns zero.
- Main test: resting minus taking, per contest. Resting is better only if the 95% interval, resampling whole nights,
  is above zero.
- Side checks, never grounds for trading: counting a fill only when a trade printed below the order; joining the bid;
  bidding the mid; and taking the ask a day before the show if still unfilled.

Hourly candles are enough: any trade at or below a resting bid's price would have had to go through it. They cannot show
the queue ahead of the order, so real fills would be fewer.
"""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from podium.audit import guard
from podium.backtest import exact_p_value
from podium.contests import CEREMONIES
from podium.fees import KALSHI_RATE, all_in
from podium.http import FetchError, fetch_json
from podium.sources.kalshi import API

DATES = CEREMONIES | {
    ("bafta", 2024): date(2024, 2, 18), ("bafta", 2026): date(2026, 2, 22), ("emmys", 2026): date(2026, 9, 14),
}
YEARS = {"24": 2024, "25": 2025, "26": 2026, "67": 2025, "68": 2026}
SERIES = {
    ("oscars", "KXOSCAR", "25 26"): "PIC DIR ACTO ACTR SUPACTO SUPACTR SPLAY ASPLAY ANIMATED INTLFILM DOCU CINE SCORE "
    "SONG EDIT PROD COSTUME SOUND MAH",
    ("golden-globes", "KXGG", "25 26"): "AFILM DIR DRAMAFILM DRAMAFILMACTO DRAMAFILMACTR DRAMATV DRAMATVACTO "
    "DRAMATVACTR FILMSUPACTO FILMSUPACTR FOREIGNFILM LSERIES LSERIESACTO LSERIESACTR MCOMFILM MCOMFILMACTO "
    "MCOMFILMACTR MCOMTV MCOMTVACTO MCOMTVACTR PODCAST SCORE SCREEN SONG STANDUP TVSUPACTO TVSUPACTR",
    ("critics-choice", "KXCRITICS", "25 26"): "ACTO ACTR ANIM ASPLAY CINE COM COMEDY COMEDYACTO COMEDYACTR "
    "COMEDYSUPACTO COMEDYSUPACTR COST DIR DRAMA DRAMAACTO DRAMAACTR DRAMASUPACTO DRAMASUPACTR EDIT FOREIGN HAIR "
    "LSERIES LSERIESACTO LSERIESACTR LSERIESSUPACTO LSERIESSUPACTR OSPLAY PIC PROD SCORE SONG STANDUP SUPACTO "
    "SUPACTR VIS",
    ("bafta", "KXBAFTA", "24 25 26"): "ACTO ACTR ASPLAY CINE DIR FILM OSPLAY SUPACTO SUPACTR",
    ("emmys", "KXEMMY", "25 26"): "CSACTO CSACTR DSACTO DSACTR LIMITEDACTO LIMITEDACTR LSACTO LSACTR LSERIES TSERIES",
    ("grammys", "KXGRAM", "67 68"): "AOTY ROTY SOTY BNA",
}
HOUR = timedelta(hours=1)


def mid(candle: dict) -> tuple[float, float]:
    return float(candle["yes_bid"]["close"]), float(candle["yes_ask"]["close"])


def find_favorite(markets: list[dict], decision: datetime, live: datetime) -> tuple | None:
    """Return the one candidate above 75c, its candles and its quote.

    Busiest markets are read first only to save requests: the search ends when the rest cannot hold a favorite.
    """
    left = 1.10  # prices in a contest can add up to a little over 1
    for market in sorted(markets, key=lambda m: -float(m["volume_fp"])):
        start, end = int((decision - 10 * 24 * HOUR).timestamp()), int(live.timestamp())
        url = f"{API}/historical/markets/{market['ticker']}/candlesticks"
        candles = fetch_json(f"{url}?start_ts={start}&end_ts={end}&period_interval=60", cache=True)["candlesticks"]
        past = [c for c in candles if c["end_period_ts"] <= decision.timestamp()]
        if not past:
            continue
        bid, ask = mid(past[-1])
        if (bid + ask) / 2 > 0.75:
            return market, candles, bid, ask
        left -= bid
        if left < 0.75:
            return None
    return None


def study(show: str, event: str, year: int) -> dict | None:
    day = DATES.get((show, year))
    if day is None:
        return None
    try:
        markets = fetch_json(f"{API}/historical/markets?event_ticker={event}&limit=1000", cache=True)["markets"]
    except FetchError as error:
        if "404" in str(error):
            return None
        raise
    winners = [m for m in markets if m["result"] == "yes"]
    midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
    if len(winners) != 1 or not midnight <= pd.Timestamp(winners[0]["close_time"]) <= midnight + 96 * HOUR:
        return {"event": event, "skip": f"{len(markets)} markets, {len(winners)} winners or wrong date"}
    decision, live = midnight - 6 * 24 * HOUR, midnight + (15 if show == "bafta" else 23) * HOUR
    found = find_favorite(markets, decision, live)
    if found is None:
        return {"event": event, "skip": "no favorite above 75c"}
    market, candles, bid, ask = found
    if ask - bid > 0.10 + 1e-9 or all_in(ask, KALSHI_RATE) > 0.97:
        return {"event": event, "skip": "spread or cost over the limit"}
    after = [c for c in candles if c["end_period_ts"] > decision.timestamp()]
    lows = [float(c["price"]["low"]) for c in after if float(c["volume"]) > 0 and c["price"].get("low")]
    low, won = min(lows, default=np.inf), float(market["result"] == "yes")
    late = [c for c in candles if c["end_period_ts"] <= (live - 24 * HOUR).timestamp()][-1]
    prices = {"rest": max(bid, min(bid + 0.01, ask - 0.01)), "join": bid, "mid": np.floor(50 * (bid + ask)) / 100}
    row = {"event": event, "night": f"{show} {year}", "cost": all_in(ask, KALSHI_RATE), "name": market["yes_sub_title"],
           "bid": bid, "ask": ask, "won": won,
           "low": low, "take": won - all_in(ask, KALSHI_RATE), "limit": prices["rest"]}
    for name, price in prices.items():
        row[f"{name}_filled"] = low <= price + 1e-9
        row[name] = won - price if row[f"{name}_filled"] else 0.0
    row["strict_filled"] = low < prices["rest"] - 1e-9
    row["strict"] = won - prices["rest"] if row["strict_filled"] else 0.0
    before = [float(c["price"]["low"]) for c in after if c["end_period_ts"] <= late["end_period_ts"]
              and float(c["volume"]) > 0 and c["price"].get("low")]
    late_cost = all_in(mid(late)[1], KALSHI_RATE)
    row["patient"] = (won - prices["rest"] if min(before, default=np.inf) <= prices["rest"] + 1e-9
                      else won - late_cost if late_cost <= 0.97 else 0.0)
    return row


def line(label: str, values: pd.Series, nights: pd.Series) -> str:
    rng, groups = np.random.default_rng(0), [g.to_numpy() for _, g in values.groupby(nights)]
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(4000)]
    low, high = 100 * np.quantile(means, [0.025, 0.975])
    return f"{label:<46} n={len(values):<3} {100 * values.mean():+6.2f} [{low:+.1f}, {high:+.1f}]"


if __name__ == "__main__":
    jobs = [(show, f"{prefix}{name}-{suffix}", YEARS[suffix]) for (show, prefix, suffixes), names in SERIES.items()
            for suffix in suffixes.split() for name in names.split()]
    rows = [r for job in jobs if (r := study(*job))]
    table = pd.DataFrame(rows)
    print(table[table["skip"].notna()].groupby("skip").size().to_string())
    table = table[table["skip"].isna()]
    guard(table, ["event"], [("bid", "ask")], "won")
    shown = ["event", "name", "bid", "ask", "limit", "low", "won", "take", "rest_filled", "rest", "strict_filled"]
    print(table[shown].round(3).to_string(index=False))
    nights, won = table["night"].nunique(), int(table["won"].sum())
    print(f"\n{len(table)} favorites, {nights} nights, {won} won. Cents per order")
    for name in ("take", "rest", "strict", "join", "mid", "patient"):
        filled = f"  filled {table[f'{name}_filled'].mean():.0%}" if f"{name}_filled" in table else ""
        print(line(name, table[name], table["night"]) + filled)
    print(line("MAIN: resting minus taking", table["rest"] - table["take"], table["night"]))
    print(line("strict minus taking", table["strict"] - table["take"], table["night"]))
    print(table.groupby(table["rest_filled"].astype(bool))["won"].agg(["size", "sum"]).to_string())
    nights = table.groupby("night").agg(favorites=("won", "size"), won=("won", "sum"), break_even=("cost", "sum"),
                                        take=("take", "mean"), rest=("rest", "mean"), filled=("rest_filled", "mean"))
    print(nights.round(2).to_string())
    # None of the 82 favorites behind the idea came from these shows, so they test it afresh. Added after the first run.
    fresh = table[table["night"].isin(["golden-globes 2025", "critics-choice 2025", "bafta 2025", "bafta 2026"])]
    for label, part in (("all", table), ("new shows", fresh), ("shows behind the idea", table.drop(fresh.index))):
        won, needed = int(part["won"].sum()), part["cost"].sum()
        chance = exact_p_value(part["cost"].to_numpy(), won)
        print(f"{label}: won {won} of {len(part)}, break-even {needed:.1f}, p={chance:.3f}")
