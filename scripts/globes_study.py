"""Do Oscar prices adjust slowly after the Golden Globes?

Design fixed on 25 December 2026, before looking at any price around a Globes night:

- Every film Globe winner is followed in the matching Oscar market on Kalshi, including those the Oscars later ignored.
- Before: the mid at 00:00 UTC, an hour before the show. After: 05:00 UTC, once it is over.
- Main test: buy the winner at the ask at 05:00 UTC, sell at the bid 7 days later, taker fees both ways.
- Worth paper trading only if the mean profit is positive in both years and its 95% interval is above zero.
- Side checks, never grounds for trading: other horizons, holding to settlement, entering at 14:00 UTC instead, only
  winners that jumped 5c or more, and pre-show Oscar favorites that lost their Globe.
"""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from podium.audit import guard
from podium.fees import KALSHI_RATE, taker_fee
from podium.http import fetch_json
from podium.resolver import pair
from podium.sources.kalshi import API

NIGHTS = {25: datetime(2025, 1, 6, tzinfo=UTC), 26: datetime(2026, 1, 12, tzinfo=UTC)}  # 00:00 UTC, before the show
# Oscar series -> Globe winners competing there. Globe screenplay is one award, so it goes where the film competed.
WINNERS = {
    25: {
        "PIC": ["The Brutalist", "Emilia Pérez"], "DIR": ["Brady Corbet"], "ACTO": ["Adrien Brody", "Sebastian Stan"],
        "ACTR": ["Fernanda Torres", "Demi Moore"], "SUPACTO": ["Kieran Culkin"], "SUPACTR": ["Zoe Saldaña"],
        "ASPLAY": ["Conclave"], "ANIMATED": ["Flow"], "INTLFILM": ["Emilia Pérez"], "SCORE": ["Challengers"],
        "SONG": ["El Mal"],
    },
    26: {
        "PIC": ["Hamnet", "One Battle After Another"], "DIR": ["Paul Thomas Anderson"],
        "ACTO": ["Wagner Moura", "Timothée Chalamet"], "ACTR": ["Jessie Buckley", "Rose Byrne"],
        "SUPACTO": ["Stellan Skarsgård"], "SUPACTR": ["Teyana Taylor"], "ASPLAY": ["One Battle After Another"],
        "ANIMATED": ["KPop Demon Hunters"], "INTLFILM": ["The Secret Agent"], "SCORE": ["Sinners"], "SONG": ["Golden"],
    },
}
HOURS = {"before": 0, "after": 5, "morning": 14, "1d": 29, "3d": 77, "7d": 173}


def quotes(ticker: str, night: datetime) -> dict[str, tuple[float, float]]:
    """Return the last hourly closing (bid, ask) at each moment, never one from later."""
    start, end = int((night - timedelta(days=30)).timestamp()), int((night + timedelta(days=8)).timestamp())
    candles = fetch_json(
        f"{API}/historical/markets/{ticker}/candlesticks?start_ts={start}&end_ts={end}&period_interval=60", cache=True
    )["candlesticks"]
    out = {}
    for name, hours in HOURS.items():
        limit = (night + timedelta(hours=hours)).timestamp()
        past = [c for c in candles if c["end_period_ts"] <= limit]
        out[name] = (float(past[-1]["yes_bid"]["close"]), float(past[-1]["yes_ask"]["close"])) if past else None
    return out


def load(job: tuple[int, str]) -> tuple[list[dict], list[str]]:
    year, series = job
    event = f"KXOSCAR{series}-{year}"
    markets = fetch_json(f"{API}/historical/markets?event_ticker={event}&limit=1000", cache=True)["markets"]
    names = [m["yes_sub_title"] for m in markets]
    matched, missing = pair(WINNERS[year][series], names)
    notes = [f"{event}: no market for {w}" for w in WINNERS[year][series] if w not in matched.values()]
    if not markets:
        return [], [f"{event}: not listed"]
    rows = []
    for market in markets:
        name = market["yes_sub_title"]
        listed = pd.Timestamp(market["open_time"]) <= NIGHTS[year]
        prices = quotes(market["ticker"], NIGHTS[year]) if listed else {}
        if not prices or any(v is None for v in prices.values()):
            if name in matched:
                notes.append(f"{event}: {name} not yet quoted")
            continue
        row = {"year": 2000 + year, "event": event, "name": name, "globe": name in matched,
               "won": float(market["result"] == "yes")}
        for key, (bid, ask) in prices.items():
            row |= {f"{key}_bid": bid, f"{key}_ask": ask, f"{key}_mid": (bid + ask) / 2}
        rows.append(row)
    return rows, notes


def trade(frame: pd.DataFrame, entry: str, leave: str) -> pd.Series:
    """Return profit per contract from buying at the ask and leaving at the bid, or at settlement."""
    cost = frame[f"{entry}_ask"] + taker_fee(frame[f"{entry}_ask"], KALSHI_RATE)
    if leave == "settle":
        return frame["won"] - cost
    return frame[f"{leave}_bid"] - taker_fee(frame[f"{leave}_bid"], KALSHI_RATE) - cost


def line(label: str, values: pd.Series, frame: pd.DataFrame) -> str:
    """Summarize in cents, resampling whole Oscar contests, since two winners in one contest move together."""
    if values.empty:
        return f"{label:<44} none"
    rng, groups = np.random.default_rng(0), [g.to_numpy() for _, g in values.groupby(frame["event"])]
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(4000)]
    low, high = 100 * np.quantile(means, [0.025, 0.975])
    years = " ".join(f"{y}: {100 * v:+.1f}" for y, v in values.groupby(frame["year"]).mean().items())
    return f"{label:<44} n={len(values):<3} {100 * values.mean():+6.2f}  [{low:+.1f}, {high:+.1f}]  {years}"


if __name__ == "__main__":
    loaded = [load((y, s)) for y in WINNERS for s in WINNERS[y]]  # one at a time: Kalshi limits request rates
    table = pd.DataFrame([r for rows, _ in loaded for r in rows])
    print("\n".join(n for _, notes in loaded for n in notes))
    guard(table, ["event", "name"], [(f"{k}_bid", f"{k}_ask") for k in HOURS], "won", "event")
    won = table[table["globe"]].copy()
    won["jump"], won["drift"] = won["after_mid"] - won["before_mid"], won["7d_mid"] - won["after_mid"]
    won["profit"], won["spread"] = trade(won, "after", "7d"), won["after_ask"] - won["after_bid"]
    columns = ["event", "name", "before_mid", "after_mid", "spread", "7d_mid", "jump", "drift", "profit", "won"]
    print(won[columns].round(3).to_string(index=False))
    print("\ncents per contract, 95% interval, by year")
    print(line("jump during the show (mid)", won["jump"], won))
    print(line("MAIN: buy 05:00, sell 7d, after costs", won["profit"], won))
    for key in ("1d", "3d", "7d"):
        print(line(f"mid move from 05:00 to {key}", won[f"{key}_mid"] - won["after_mid"], won))
    print(line("mid move from 14:00 to 7d", won["7d_mid"] - won["morning_mid"], won))
    print(line("buy 14:00, sell 7d, after costs", trade(won, "morning", "7d"), won))
    print(line("buy 05:00, hold to the Oscars, after costs", trade(won, "after", "settle"), won))
    big = won[won["jump"] >= 0.05]
    print(line("jumped 5c+: mid move from 05:00 to 7d", big["drift"], big))
    print(line("jumped 5c+: buy 05:00, sell 7d, after costs", big["profit"], big))
    top = table.loc[table.groupby("event")["before_mid"].idxmax()]
    top = top[~top["globe"]]
    print(line("favorite without a Globe: jump", top["after_mid"] - top["before_mid"], top))
    print(line("favorite without a Globe: 05:00 to 7d", top["7d_mid"] - top["after_mid"], top))
