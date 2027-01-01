"""Record the favorite of every award contest, at any price, to see whether the 75c cut-off matters.

Fixed on 1 January 2027, before any of these shows' entry windows had opened. The main test in `favorites.py` bets only
above 75c, a cut-off chosen after seeing past results. This runs beside it and never changes it:

- Shows: every award night with one known date and live markets (`TRACKED`), from the 2027 Golden Globes on. Critics
  Choice is left out because its window had closed.
- One paper contract's worth per contest, on the candidate with the highest mid price, in the same 36-hour window as the
  main test, at the cheapest venue. A contest is skipped when its leader has a spread above 10c: there is no real price.
- Scored in four fixed price groups, `GROUPS`, each bet counted once whatever its size.
- No pass mark, so nothing here can pass. Past favorites priced 40-50c, 50-60c, 60-75c and above 75c made -9.1c,
  +0.4c, -2.1c and +10.9c, with few bets and wide ranges. A group that does well is an idea for a new test on later
  shows, not a reason to bet.
- Bets above 75c largely repeat the main test's own bets, so they are not extra evidence for it.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from .favorites import MAX_SPREAD, entry_window
from .fees import all_in
from .http import FetchError, fetch_json
from .paper import Ledger
from .sources.kalshi import API
from .sources.polymarket import CLOB, best_ask

STRATEGY = "track-favorites-v1"
LEDGER = "data/tracking_ledger.csv"
BANKROLL = 100.0  # at the ledger's 1% stake, about $1 a contest
GROUPS = [(0.0, 0.50), (0.50, 0.60), (0.60, 0.75), (0.75, 1.0)]

# Dates from the shows' own announcements or Wikipedia, read on 1 January 2027.
TRACKED: dict[tuple[str, int], date] = {
    ("golden-globes", 2027): date(2027, 1, 10),
    ("grammys", 2027): date(2027, 2, 7),
    ("nfl", 2027): date(2027, 2, 13),
    ("bafta", 2027): date(2027, 2, 21),
    ("sag", 2027): date(2027, 2, 28),
    ("oscars", 2027): date(2027, 3, 14),
    ("nfl-draft", 2027): date(2027, 4, 29),
}


def windows(now: datetime | None = None) -> dict[str, str]:
    """Return each tracked show with 'open', 'closed', or when its window opens."""
    now, status = now or datetime.now(UTC), {}
    for (show, _), day in TRACKED.items():
        opens, closes = entry_window(day)
        status[show] = "closed" if now >= closes else "open" if now >= opens else f"opens {opens:%Y-%m-%d %H:%M} UTC"
    return status


def pick(aligned: pd.DataFrame, read_ask=best_ask) -> tuple[pd.DataFrame, list[str]]:
    """Return the favorite of each contest with its cheapest price, and the contests that had no usable price.

    A missing bid counts as 0 and a missing ask as 1, so an empty book shows up as a wide spread instead of vanishing
    and letting a long shot pass for the favorite.
    """
    years = {f"{show}/{year}" for show, year in TRACKED}
    parts = aligned["contest"].str.split("/")
    table = aligned[(parts.str[0] + "/" + parts.str[2]).isin(years)].copy()
    table["low"], table["high"] = table["bid"].fillna(0.0), table["ask"].fillna(1.0)
    table["mid"] = (table["low"] + table["high"]) / 2
    rows, skipped = [], []
    for contest, part in table.groupby("contest"):
        leaders = part.sort_values("mid", ascending=False, kind="stable").drop_duplicates("venue")
        leaders = leaders[leaders["high"] - leaders["low"] <= MAX_SPREAD + 1e-9]
        if leaders.empty:
            skipped.append(contest)
            continue
        found = []
        for _, row in part[part["key"] == leaders.iloc[0]["key"]].iterrows():
            ask, size = row["high"], row["ask_size"]
            if row["high"] - row["low"] > MAX_SPREAD + 1e-9:
                continue
            if row["venue"] == "polymarket":  # its listing carries no size and can lag the book
                ask, size = read_ask(row["market_id"])
            if np.isnan(ask) or ask - row["low"] > MAX_SPREAD + 1e-9 or all_in(ask, row["fee_rate"]) >= 1:
                continue
            found.append({"contest": contest, "candidate": row["key"], "venue": row["venue"],
                          "market_id": row["market_id"], "ask": ask, "cost": all_in(ask, row["fee_rate"]),
                          "probability": row["mid"], "ask_size": size})
        if found:
            rows.append(min(found, key=lambda bet: bet["cost"]))
        else:
            skipped.append(contest)
    columns = ["contest", "candidate", "venue", "market_id", "ask", "cost", "probability", "ask_size"]
    return pd.DataFrame(rows, columns=columns), skipped


def place(ledger: Ledger, picks: pd.DataFrame) -> pd.DataFrame:
    """Record the picks of contests that have none yet, so a second run cannot add a new favorite to an old contest."""
    table = ledger.read()
    held = set(table.loc[table["strategy"] == STRATEGY, "contest"])
    return ledger.place(picks[~picks["contest"].isin(held)], BANKROLL, strategy=STRATEGY)


def fetch_result(venue: str, market_id: str) -> bool | None:
    """Return whether a market settled YES, or `None` while it is open, disputed, void or split by a tie."""
    if venue == "kalshi":
        try:
            market = fetch_json(f"{API}/markets/{market_id}")["market"]
        except FetchError as error:  # months after a show the market moves to the archive
            if not str(error).startswith("404"):
                raise
            market = fetch_json(f"{API}/historical/markets/{market_id}")["market"]
        # Only a finished settlement counts: a proposed result can still be disputed.
        final = market["status"] in ("settled", "finalized")
        return {"yes": True, "no": False}.get(market["result"]) if final else None
    market = fetch_json(f"{CLOB}/markets/{market_id}")
    winners = [t["outcome"].lower() for t in market["tokens"] if t.get("winner")]
    return winners[0] == "yes" if market.get("closed") and len(winners) == 1 else None


def settle(ledger: Ledger, now: datetime | None = None, result=fetch_result) -> tuple[int, list[str]]:
    """Settle open picks from the exchanges' own results, and return how many, and those still open after their show."""
    now, done, waiting = now or datetime.now(UTC), 0, []
    table = ledger.read()
    for pick_ in table[(table["strategy"] == STRATEGY) & table["won"].isna()].to_dict("records"):
        show, _, year = pick_["contest"].split("/")
        if now.date() <= TRACKED[(show, int(year))]:
            continue
        won = result(pick_["venue"], pick_["market_id"])
        if won is None:
            waiting.append(pick_["contest"])
            continue
        ledger.settle(pick_["contest"], pick_["candidate"] if won else "(someone else)")
        done += 1
    return done, waiting


def report(ledger: pd.DataFrame) -> pd.DataFrame:
    """Score the settled picks by price group. Nights matter more than bets: one show's results move together."""
    mine = ledger[ledger["strategy"] == STRATEGY]
    rows = []
    for low, high in GROUPS:
        part = mine[(mine["probability"] > low) & (mine["probability"] <= high)]
        done = part[part["won"].notna()]
        cost, won = done["cost"].astype(float), done["won"].astype(float)
        rows.append({"price": f"{100 * low:.0f}c to {100 * high:.0f}c", "open": len(part) - len(done),
                     "settled": len(done), "shows": done["contest"].str.split("/").str[0].nunique(),
                     "won": int(won.sum()), "needed": round(float(cost.sum()), 1),
                     "cents_per_contract": round(100 * float((won - cost).mean()), 1) if len(done) else np.nan})
    return pd.DataFrame(rows)
