"""Can Netflix's own chart history beat Kalshi's prices for next week's #1 and #2 in the US?

Model: `podium/netflix.py`, built only on charts up to December 2024 and then left alone. From July 2022 to then it beat
the past record of each rank on all four charts (log loss 1.26 against 1.58 for #1 movies, 1.17 against 1.34 for #1
shows, 1.47 against 1.64 and 1.62 against 1.68 for #2), but it cannot name new releases.
Design fixed on 26 December 2026. No #1 price had been downloaded for these markets' first day. The #2 prices had, for
the first-day selling test, so their results are partly known in total, though never against this model:

- Markets: the weekly #1 and #2 US show and movie events, titles listed within an hour of the event's first market.
- Known at the time: the last chart published (Tuesday 21:00 UTC) before the bet, which must be the week just before the
  one being judged. The model is refitted for every week on earlier charts only.
- When: the first 10-minute mark, from one hour after the event opens and within its first 24 hours, at which at least
  80% of titles have a spread of 10c or less and their mids add up to 0.7 to 1.4. Early books are often empty.
- Market's view: mids of those titles, scaled to add up to one.
- Our view: leave the market's total for titles NOT on the last chart alone. Share its total for current titles the way
  the model would, then average that with the market's own prices, half and half. Nothing is fitted to prices.
- MAIN: one bet per event at most, YES or NO on a current title, where our view beats the full cost (ask plus taker fee)
  by the most, if by 3c or more, at a cost of at most 97c. Hold to settlement.
- SKILL: log loss of our view against the market's, per event, over current titles and "something new".
- Intervals resample whole weeks. The seventh idea on culture markets, so ranges are 99.29%, not 95%.
- Sealed: the newest third of the weeks, opened with `--holdout` after the older result is recorded.
- Pass: MAIN makes money on older and sealed weeks and its range over all weeks is above zero. If only SKILL passes the
  same three conditions, the model knows something but not enough to pay the costs: a lead for paper, not a pass.
- What it can show: about 200 bets near 50c reveal roughly 12c a contract or more. SKILL can show smaller differences.

Older weeks (before 4 May 2026), recorded before the rest were opened: 82 events, 86 left out because no usable book
formed in the first 24 hours. SKILL -0.037 [-0.114, 0.066], so our view was slightly less accurate than the market.
MAIN +2.7c a contract [-12.1, 17.5] on 51 bets, against +13.9c expected.

Result: failed. All 137 usable events: SKILL -0.052 [-0.116, 0.023], worse on older and sealed weeks and in all four
markets. MAIN +2.0c [-7.1, 10.9] on 101 bets, sealed +1.3c, against +13.8c expected.

Correction, 29 December 2026, written before reading any result it changes. An independent review found that asking for
exactly one winner dropped events won by a title Kalshi had not listed. Every listed title lost there, so leaving
them out skewed the sample. They now count. The seal is already broken, so the new figures replace the old ones as a
correction and are not a fresh test. The rule, the pass mark and the verdict's conditions stay as they were.
Corrected result: SKILL -0.052 [-0.113, 0.022] on 139 events, MAIN +1.9c [-7.0, 10.7] on 103 bets. Still failed.
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from podium.audit import guard_first_day
from podium.fees import KALSHI_RATE, all_in
from podium.firstday import collect_all, list_markets
from podium.netflix import SOURCE, build_chart, features, title_key, walk_forward

SERIES = {"KXNETFLIXRANKSHOW": "show 1", "KXNETFLIXRANKMOVIE": "movie 1",
          "KXNETFLIXRANKSHOWRUNNERUP": "show 2", "KXNETFLIXRANKMOVIERUNNERUP": "movie 2"}
BAR, EDGE, MAX_COST, MAX_SPREAD = 1 - 0.05 / 7, 0.03, 0.97, 0.10
STEP = 600


def load_chart(folder: Path) -> pd.DataFrame:
    tables = []
    for name in ("countries", "global"):
        path = folder / f"{name}.tsv"
        if not path.exists():
            urllib.request.urlretrieve(SOURCE.format(name), path)
        tables.append(pd.read_csv(path, sep="\t", na_values=["N/A"]))
    return features(build_chart(*tables))


def settled_book(event: pd.DataFrame, have: dict[str, dict]) -> tuple[int, pd.DataFrame] | None:
    """Return the first mark with a usable book, and the titles quoted tightly there."""
    marks = {t: {k: (bid, ask) for k, bid, ask in have[t]["marks"]} for t in event["ticker"]}
    for k in range(6, 144):
        rows = [(t, *marks[t][k]) for t in event["ticker"] if k in marks[t]]
        book = pd.DataFrame(rows, columns=["ticker", "bid", "ask"])
        tight = book[book["ask"] - book["bid"] <= MAX_SPREAD + 1e-9]
        if len(tight) >= 0.8 * len(event) and 0.7 <= (tight["bid"] + tight["ask"]).sum() / 2 <= 1.4:
            return k, tight.assign(mid=(tight["bid"] + tight["ask"]) / 2)
    return None


def judge(event: pd.DataFrame, have: dict[str, dict], chances: pd.DataFrame) -> dict:
    """Return how the model and the market did on one event, and the bet if there is one."""
    first = event.iloc[0]
    target = pd.Timestamp((first["last_close"] - pd.Timedelta(days=1)).date())
    target -= pd.Timedelta(days=(target.weekday() + 1) % 7)  # the Sunday that ends the chart week
    out = {"area": first["area"], "event": first["event"], "week": target}
    book = settled_book(event, have)
    if book is None:
        return out | {"skip": "no usable book"}
    k, quotes = book
    known = target - pd.Timedelta(days=7)
    if (known + pd.Timedelta(days=2, hours=21)).tz_localize("UTC") > first["start"] + pd.Timedelta(seconds=k * STEP):
        return out | {"skip": "last chart not out yet"}
    now = chances[(chances["week"] == known) & (chances["area"] == first["area"])]
    quotes = quotes.merge(event[["ticker", "title", "result"]], on="ticker")
    quotes["key"] = quotes["title"].map(title_key)
    quotes = quotes.merge(now[["key", "chance", "rank"]], on="key", how="left")
    current = quotes["chance"].notna()
    if not current.any():
        return out | {"skip": "no current title matched"}
    quotes["market"] = quotes["mid"] / quotes["mid"].sum()
    mass = quotes.loc[current, "market"].sum()
    quotes["model"] = quotes["chance"] / quotes["chance"].sum() * mass
    quotes["ours"] = (quotes["market"] + quotes["model"]) / 2
    won = (quotes["result"] == "yes") & current
    for name in ("market", "model", "ours"):
        out[name] = -np.log(max(quotes.loc[won, name].sum() if won.any() else 1 - mass, 1e-3))
    out |= {"matched": int(current.sum()), "leader": bool((quotes["rank"] == 1).any()), "current_won": bool(won.any()),
            "hour": k / 6}
    mine = quotes[current]
    sides = pd.concat([mine.assign(side="yes", pays=mine["ask"], view=mine["ours"], hit=mine["result"] == "yes"),
                       mine.assign(side="no", pays=1 - mine["bid"], view=1 - mine["ours"], hit=mine["result"] == "no")])
    sides = sides[sides["pays"] < 1].copy()
    sides["cost"] = [all_in(p, KALSHI_RATE) for p in sides["pays"]]
    sides["edge"] = sides["view"] - sides["cost"]
    sides = sides[(sides["edge"] >= EDGE) & (sides["cost"] <= MAX_COST)].sort_values(["edge", "ticker"])
    if len(sides):
        bet = sides.iloc[-1]
        out |= {"side": bet["side"], "title": bet["title"], "cost": bet["cost"], "edge": bet["edge"],
                "profit": float(bet["hit"]) - bet["cost"]}
    return out


def spread(values: pd.Series, weeks: pd.Series, confidence: float) -> tuple[float, float]:
    table = values.groupby(weeks).agg(["sum", "size"]).to_numpy(float)
    draws = table[np.random.default_rng(0).integers(0, len(table), (20000, len(table)))].sum(axis=1)
    return tuple(np.quantile(draws[:, 0] / draws[:, 1], [(1 - confidence) / 2, (1 + confidence) / 2]))


def show(label: str, part: pd.DataFrame, confidence: float = BAR) -> None:
    gain = part["market"] - part["ours"]
    low, high = spread(gain, part["week"], confidence)
    print(f"{label:<9} SKILL {len(part):>3} events  log loss: market {part['market'].mean():.3f}, ours "
          f"{part['ours'].mean():.3f}, model alone {part['model'].mean():.3f}; "
          f"gain {gain.mean():+.3f} [{low:+.3f}, {high:+.3f}]")
    bets = part[part["profit"].notna()]
    if len(bets) < 5:
        print(f"{'':<9} MAIN  {len(bets)} bets, too few")
        return
    low, high = spread(bets["profit"], bets["week"], confidence)
    print(f"{'':<9} MAIN  {len(bets):>3} bets  {100 * bets['profit'].mean():+.1f}c a contract [{100 * low:+.1f}, "
          f"{100 * high:+.1f}], expected {100 * bets['edge'].mean():+.1f}c; won {(bets['profit'] > 0).sum()}, needed "
          f"{bets['cost'].sum():.1f}; {100 * (bets['side'] == 'no').mean():.0f}% on NO")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True, help="downloaded prices; missing ones are fetched")
    parser.add_argument("--charts", required=True, help="folder for Netflix's two chart files")
    parser.add_argument("--holdout", action="store_true", help="also open the newest third of the weeks")
    options = parser.parse_args()
    markets = list_markets(SERIES)
    markets["last_close"] = markets.groupby("event")["closed"].transform("max")
    have, new = collect_all(markets, Path(options.work))
    if new:
        print("downloaded; run again for the result")
        raise SystemExit
    guard_first_day(markets, have)
    chart = load_chart(Path(options.charts))
    chances = []
    for area in SERIES.values():
        kind, place = area.split()
        found = walk_forward(chart, kind, int(place), "2024-12-22", str(chart["week"].max().date()))
        chances.append(found.assign(area=area, key=found["title"].map(title_key)))
    chances = pd.concat(chances)
    weeks = sorted(markets["week"].unique())
    cut = weeks[len(weeks) * 2 // 3]
    if not options.holdout:
        markets = markets[markets["week"] < cut]
    table = pd.DataFrame([judge(event, have, chances) for _, event in markets.groupby("event")])
    print(f"{len(table)} events, sealed from the week of {cut:%Y-%m-%d}")
    print("left out:", json.dumps(table["skip"].value_counts().to_dict() if "skip" in table else {}))
    table = table[table["skip"].isna()] if "skip" in table else table
    table["profit"] = table.get("profit", np.nan)
    print(f"last week's leader found in {100 * table['leader'].mean():.0f}% of events, {table['matched'].mean():.1f} "
          f"current titles each; median entry {table['hour'].median():.1f} hours after opening\n")
    late = table["week"] >= cut - pd.Timedelta(days=1)
    show("older", table[~late])
    if options.holdout:
        show("sealed", table[late])
        show("all", table)
    print("\nby market, 95% ranges")
    for area, part in table.groupby("area"):
        show(area, part, 0.95)
