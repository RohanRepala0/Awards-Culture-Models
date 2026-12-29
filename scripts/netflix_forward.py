"""Paper score of the first-day rule on new US "#2 on Netflix" weeks. Run it weekly; it never places an order.

Frozen on 25 December 2026, before any market it will be judged on had opened:

- Markets: the weekly #2 US show and movie events that open on or after 26 December 2026.
- Rule: `podium/firstday.py`, resting offers, unchanged. Fills are replayed from Kalshi's public trades after each event
  settles, so nothing has to run during the week. A fill needs a real buyer who paid more than the offer.
- Judged once, after 52 chart weeks: it passes if profit per contract is above zero with its whole 95% range. Scores
  before then are progress, not a verdict, and no reason to change the rule or to bet real money.
- An event counts once, when every title has settled yes or no with one winner at most. It is scored no sooner than a
  day after it closes.
- Corrected on 29 December 2026, before any event it covers had opened: the rule used to ask for exactly one winner.
  That dropped weeks won by a title Kalshi had not listed, using something known only after the result. The offers
  themselves are unchanged.

Each title of a scored event is one row in data/netflix_forward.csv.
"""

import argparse
from pathlib import Path

import pandas as pd

from podium.api import DATA
from podium.audit import guard_first_day
from podium.firstday import collect_all, line, list_markets, score

STRATEGY, WEEKS = "netflix-us-first-day-v1", 52
STARTS = pd.Timestamp("2026-12-26", tz="UTC")
SERIES = {"KXNETFLIXRANKSHOWRUNNERUP": "us", "KXNETFLIXRANKMOVIERUNNERUP": "us"}
LEDGER = DATA / "netflix_forward.csv"


def update(ledger: pd.DataFrame, offers: pd.DataFrame) -> pd.DataFrame:
    """Add newly scored titles, never touching a row already there."""
    fresh = offers[~offers["ticker"].isin(ledger["ticker"])] if len(ledger) else offers
    return pd.concat([ledger, fresh], ignore_index=True) if len(ledger) else fresh.reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True, help="scratch file for downloaded prices")
    options = parser.parse_args()
    ledger = pd.read_csv(LEDGER, parse_dates=["week"]) if LEDGER.exists() else pd.DataFrame()
    markets = list_markets(SERIES, cache=False)
    closed = markets.groupby("event")["closed"].transform("max")
    markets = markets[(markets["start"] >= STARTS) & (closed <= pd.Timestamp.now("UTC") - pd.Timedelta(days=1))]
    if len(ledger):
        markets = markets[~markets["event"].isin(ledger["event"])]
    if len(markets):
        have, _ = collect_all(markets, Path(options.work))
        guard_first_day(markets, have)  # nothing is scored from faulty rows
        offers, _ = score(markets, have)
        offers.insert(0, "strategy", STRATEGY)
        ledger = update(ledger, offers.drop(columns="area").round({"profit": 4}))
        ledger.to_csv(LEDGER, index=False)
    if ledger.empty:
        print(f"No new week has settled yet. The first one opens on or after {STARTS:%d %B %Y}.")
        raise SystemExit
    for event, part in ledger[ledger["event"].isin(markets["event"])].groupby("event"):
        print(f"new: {event}  {part['size'].sum():.0f} contracts sold, ${part['profit'].sum():+.2f}")
    done = ledger["week"].nunique()
    print(f"{done} of {WEEKS} weeks, {ledger['event'].nunique()} events, {ledger['size'].sum():.0f} contracts, "
          f"${ledger['profit'].sum():+.2f}")
    if done >= 5:
        print(line("so far", ledger, 0.95))
    print("Time to judge it." if done >= WEEKS else "Progress only: it is judged once, after 52 weeks.")
