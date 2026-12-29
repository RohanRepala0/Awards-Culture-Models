"""Do NFL Draft prices keep moving after a report is published?

Design fixed on 25 December 2026, before fetching any price around a report:

- Reports: every Pro Football Rumors post from 1 April 2026 to draft night that makes a directional claim about a named
  player with a matching Kalshi contract, coded from the text alone (`data/draft_reports.csv`). One claim per post, the
  first in the headline. Routine visits, profiles, polls and trade talk are left out, and so are posts later updated and
  reposted, since their time stamp is not when the news broke.
- Main test: 5 minutes after publication buy the side the report favors at the ask, sell at the bid 24 hours later, or
  30 minutes before the draft if that is sooner. Taker fees both ways.
- Worth building a model only if the mean profit is positive and its 95% interval, resampling players, is above zero.
- Side checks, never grounds for trading: other horizons, the move in the day before publication, and entering 5 minutes
  after the earliest insider post the article cites (within a day of it).

One draft only: Kalshi's 2025 draft contracts are not in its archive.
"""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from podium.audit import guard
from podium.fees import KALSHI_RATE, taker_fee
from podium.http import fetch_json
from podium.sources.kalshi import API

LAST_EXIT = datetime(2026, 4, 23, 23, 30, tzinfo=UTC)
HOUR, ENTRY = timedelta(hours=1), timedelta(minutes=5)


def candles(ticker: str, published: datetime) -> list[dict]:
    """Return one-minute candles from two days before publication to a day after."""
    start, end = int((published - 48 * HOUR).timestamp()), int((published + 25 * HOUR).timestamp())
    url = f"{API}/historical/markets/{ticker}/candlesticks?start_ts={start}&end_ts={end}&period_interval=1"
    return fetch_json(url, cache=True)["candlesticks"]


def quote(points: list[dict], moment: datetime, side: str) -> tuple[float, float]:
    """Return the last (bid, ask) for the report's side at or before a moment, or NaN when nothing was quoted yet."""
    past = [c for c in points if c["end_period_ts"] <= moment.timestamp()]
    if not past:
        return np.nan, np.nan
    bid, ask = float(past[-1]["yes_bid"]["close"]), float(past[-1]["yes_ask"]["close"])
    return (bid, ask) if side == "yes" else (1 - ask, 1 - bid)


def profit(entry: tuple[float, float], leave: tuple[float, float]) -> float:
    return leave[0] - taker_fee(leave[0], KALSHI_RATE) - entry[1] - taker_fee(entry[1], KALSHI_RATE)


def line(label: str, table: pd.DataFrame, column: str) -> str:
    """Summarize in cents, resampling players, since reports about one player overlap."""
    valid = table[table[column].notna()]
    rng, groups = np.random.default_rng(0), [g.to_numpy() for _, g in valid.groupby("player")[column]]
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(4000)]
    low, high = 100 * np.quantile(means, [0.025, 0.975])
    value = valid[column]
    summary = f"n={len(value):<3} {100 * value.mean():+6.2f} [{low:+.1f}, {high:+.1f}]"
    return f"{label:<50} {summary} up {(value > 0).mean():.0%}"


if __name__ == "__main__":
    reports = pd.read_csv("data/draft_reports.csv")
    reports = reports[reports["reposted"] == 0]
    rows = []
    for report in reports.itertuples():
        published = datetime.fromisoformat(report.published_utc).replace(tzinfo=UTC)
        points = candles(report.ticker, published)
        at = lambda moment: quote(points, min(moment, LAST_EXIT), report.side)  # noqa: B023, E731
        middle = lambda moment: sum(at(moment)) / 2  # noqa: B023, E731
        entry = at(published + ENTRY)
        parts = report.ticker.split("-")
        row = {
            "time": report.published_utc[5:16], "contract": report.ticker.removeprefix("KXNFLDRAFT"),
            "side": report.side, "player": parts[1][2:] if parts[0].endswith("TEAM") else parts[-1],
            "bid": entry[0], "ask": entry[1], "mid": sum(entry) / 2, "spread": entry[1] - entry[0],
            "day_before": middle(published) - middle(published - 24 * HOUR),
            "profit": profit(entry, at(published + 24 * HOUR)),
        }
        for hours in (1, 6, 24):
            row[f"move_{hours}h"] = middle(published + hours * HOUR) - sum(entry) / 2
        if isinstance(report.source_utc, str):
            source = datetime.fromisoformat(report.source_utc).replace(tzinfo=UTC)
            first = at(source + ENTRY)
            row["source_move"] = middle(source + 24 * HOUR) - sum(first) / 2
            row["source_profit"] = profit(first, at(source + 24 * HOUR))
        rows.append(row)
    table = pd.DataFrame(rows)
    guard(table, ["contract", "side", "time"], [("bid", "ask")])
    print(table.round(3).to_string(index=False))
    traded = table[table["profit"].notna()].copy()
    print(f"\n{len(traded)} of {len(table)} reports had a quote. Cents per contract, 95% interval")
    print(line("MAIN: buy 5 min after, sell 24h, after costs", traded, "profit"))
    print(line("mid move in the 24h before publication", traded, "day_before"))
    for hours in (1, 6, 24):
        print(line(f"mid move from 5 min to {hours}h after", traded, f"move_{hours}h"))
    print(line("insider post: mid move from 5 min to 24h", traded, "source_move"))
    print(line("insider post: buy 5 min, sell 24h, after costs", traded, "source_profit"))
    print(line("spread at entry", traded, "spread"))
