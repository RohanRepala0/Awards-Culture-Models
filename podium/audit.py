"""Check the data before trusting a test run on it.

A test can follow every rule and still be wrong because a row is repeated, a price came from after the answer was known,
or a result was recorded wrongly. These checks read every row and say exactly what is affected. `reconcile` goes further
and compares recorded winners with a source that is not the exchange, because two copies of one source always agree.

The checks are adapted from Kitty Research Lab's sports-research-skills (MIT), rewritten for prices and contests.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .api import DATA

KEYS = ["contest", "candidate", "days_before"]
# Shows where two winners in one contest would be a fault. Sales and review scores are ladders, where many levels win.
ONE_WINNER = {"billboard", "spotify", "netflix"}
LEAK = 4  # times the correlation that chance alone would give
MIN_LEAK_CONTESTS = 100
CHARTS = {"KXNETFLIXRANKMOVIE": ("US", "movie"), "KXNETFLIXRANKSHOW": ("US", "show"),
          "KXNETFLIXRANKMOVIEGLOBAL": ("world", "movie"), "KXNETFLIXRANKSHOWGLOBAL": ("world", "show")}


def fingerprint(path: str | Path) -> str:
    """Return a short hash of a file, to show later which version of the data a test read."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _names(values) -> str:
    values = sorted({str(v) for v in values})
    return ", ".join(values[:3]) + (f" and {len(values) - 3} more" if len(values) > 3 else "")


def audit(table: pd.DataFrame, name: str, sealed_from: pd.Timestamp | None = None) -> list[str]:
    """Return every fault found, or an empty list. Each names what it affects.

    Rows from `sealed_from` on are left out of the one check that compares prices with results.
    """
    faults = []

    def found(bad: pd.Series, text: str) -> None:
        if bad.any():
            faults.append(f"{text}: {int(bad.sum())} rows, in {_names(table.loc[bad, 'contest'])}")

    needed = [*KEYS, "date", "show", "bid", "ask", "fee_rate", "won"]
    found(table[needed].isna().any(axis=1), "missing values")
    found(table.duplicated(KEYS, keep=False), "the same candidate listed twice at one time")
    found((table["bid"] < 0) | (table["ask"] > 1) | (table["bid"] > table["ask"]), "impossible prices")
    found(~table["won"].isin([0, 1]), "a result that is neither won nor lost")
    found(table["days_before"] <= 0, "a price from after the close")
    found(table.groupby(["contest", "candidate"])["won"].transform("nunique") > 1, "a result that changes between rows")
    found(table.groupby("contest")["date"].transform("nunique") > 1, "a contest with more than one date")
    single = table["show"].isin(ONE_WINNER) | (name == "awards")
    winners = table["candidate"].where(table["won"] == 1).groupby(table["contest"]).transform("nunique")
    found(single & (winners > 1), "more than one winner")

    # A copy under another name has the same date, field, prices and results. Prices must vary, or empty books match.
    copies: dict[tuple, list[str]] = {}
    ordered = table.sort_values(["contest", "days_before", "candidate"])
    fields = [ordered[c].tolist() for c in ("contest", "date", "candidate", "days_before", "bid", "ask", "won")]
    listed: dict[str, list[tuple]] = {}
    for contest, *row in zip(*fields, strict=True):
        listed.setdefault(contest, []).append(tuple(row))
    for contest, rows in listed.items():
        if len({row[3] for row in rows}) > 2:
            copies.setdefault(tuple(rows), []).append(contest)
    faults += [f"one contest under several names: {_names(same)}" for same in copies.values() if len(same) > 1]

    # What a price did earlier may hint at what the last price missed, but only faintly. A strong link means that the
    # earlier data had already seen the result. The size is not reported, since that would half answer an idea. Each
    # contest counts once, at its price nearest 50c: fifteen levels of one album's sales are not fifteen facts.
    older = table if sealed_from is None else table[table["date"] < sealed_from]
    mid = older.assign(mid=(older["bid"] + older["ask"]) / 2).drop_duplicates(KEYS)
    wide = mid.pivot(index=["contest", "candidate"], columns="days_before", values="mid")
    won = mid.groupby(["contest", "candidate"])["won"].first()
    days = sorted(wide.columns)
    for now, then in zip(days, days[1:], strict=False):
        both = wide[[now, then]].dropna()
        both = both[both[now].between(0.05, 0.95)]
        both = both.loc[(both[now] - 0.5).abs().sort_values(kind="stable").index]
        both = both[~both.index.get_level_values("contest").duplicated()]
        move, missed = both[now] - both[then], won.reindex(both.index) - both[now]
        if len(both) >= MIN_LEAK_CONTESTS and move.std() > 0 and missed.std() > 0:
            if abs(np.corrcoef(move, missed)[0, 1]) > LEAK / np.sqrt(len(both)):
                faults.append(f"prices {then} days out know too much about the result; check their time stamps")
    return faults


def _outcome(ours: list[str], truth: str | None, key) -> str:
    """Say whether a recorded winner agrees with the other source. Unknown is never counted as agreement."""
    if not truth:
        return "unknown: not in the other source"
    if not ours:
        return "no listed candidate won"
    left, right = key(ours[0]), key(truth)
    if len(ours) == 1 and left == right:
        return "match"
    return "check by hand" if set(left.split()) & set(right.split()) else "MISMATCH"


def reconcile_oscars(history: pd.DataFrame, nominees: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compare the Oscar winners in the price history with an independent list of Oscar results."""
    from .netflix import title_key

    nominees = pd.read_csv(DATA / "oscar_precursors.csv") if nominees is None else nominees
    truth = nominees[nominees["won"] == 1].groupby("contest")["candidate"].first()
    rows = []
    for contest, part in history[history["show"] == "oscars"].groupby("contest"):
        ours, real = part.loc[part["won"] == 1, "candidate"].unique().tolist(), truth.get(contest)
        # The market may add the film to a person's name, so its first part is compared.
        short = [re.split(r" [-–] ", w)[0] for w in ours]
        rows.append({"contest": contest, "recorded": "; ".join(ours), "other_source": real,
                     "outcome": _outcome(short, real, title_key)})
    return pd.DataFrame(rows)


def reconcile_netflix(culture: pd.DataFrame, countries: pd.DataFrame, world: pd.DataFrame) -> pd.DataFrame:
    """Compare Kalshi's weekly Netflix winners with the charts that Netflix publishes."""
    from .netflix import KINDS, title_key

    us = countries[(countries["country_iso2"] == "US") & (countries["weekly_rank"] == 1)]
    us = us.assign(kind=us["category"].map(KINDS), area="US")
    # Netflix splits the world list by language. Kalshi's rules do not say which list counts, but every one of the 87
    # settled weeks with a winner followed the English one, even when a title in another language was watched more.
    world = world[(world["weekly_rank"] == 1) & world["category"].str.endswith("(English)")]
    world = world.assign(kind=np.where(world["category"].str.startswith("Films"), "movie", "show"), area="world")
    charts = pd.concat([us, world])
    charts["title"] = charts["season_title"].fillna(charts["show_title"])
    truth = charts.set_index(["area", "kind", "week"])["title"].to_dict()
    rows = []
    for (series, contest), part in culture[culture["series"].isin(CHARTS)].groupby(["series", "contest"]):
        week = part["date"].iloc[0] - pd.Timedelta(days=1)
        week -= pd.Timedelta(days=(week.weekday() + 1) % 7)  # the Sunday that ends the chart week
        ours = part.loc[part["won"] == 1, "candidate"].unique().tolist()
        real = truth.get((*CHARTS[series], f"{week:%F}"))
        rows.append({"contest": contest, "recorded": "; ".join(ours), "other_source": real,
                     "outcome": _outcome(ours, real, title_key)})
    return pd.DataFrame(rows)
